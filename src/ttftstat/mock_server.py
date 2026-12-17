"""Built-in zero-dependency loopback (127.0.0.1) SSE & NDJSON simulator for demos and tests."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import TracebackType
from typing import Any, Literal

WireFormat = Literal["openai", "anthropic", "ollama", "raw-sse"]


@dataclass(frozen=True)
class SimulationProfile:
    """Synthetic latency, reasoning, cadence, and jitter profile for loopback SSE streaming."""

    name: str
    model: str
    wire_format: WireFormat = "openai"
    header_delay_ms: float = 2.0
    prefill_delay_ms: float = 12.0
    reasoning_chunks: tuple[str, ...] = ()
    content_chunks: tuple[str, ...] = (
        "Zero",
        "-dep",
        " streaming",
        " probe",
        " measures",
        " true",
        " TTFT",
        " and",
        " tail",
        " jitter.",
    )
    base_itl_ms: float = 4.0
    jitter_pattern_ms: tuple[float, ...] = (0.0, 0.4, -0.2, 0.5, 0.1, -0.3)
    stall_indices: tuple[int, ...] = ()
    stall_duration_ms: float = 265.0
    send_empty_role_chunk: bool = True

    def scaled(self, factor: float) -> SimulationProfile:
        """Return a time-scaled copy (e.g. factor=0.15 for sub-100ms integration tests)."""
        return replace(
            self,
            header_delay_ms=self.header_delay_ms * factor,
            prefill_delay_ms=self.prefill_delay_ms * factor,
            base_itl_ms=self.base_itl_ms * factor,
            jitter_pattern_ms=tuple(j * factor for j in self.jitter_pattern_ms),
            stall_duration_ms=self.stall_duration_ms * factor,
        )


BUILTIN_PROFILES: dict[str, SimulationProfile] = {
    "fast-local": SimulationProfile(
        name="fast-local",
        model="vllm-llama-3.3-70b-fp8",
        wire_format="openai",
        header_delay_ms=1.5,
        prefill_delay_ms=11.0,
        reasoning_chunks=(),
        content_chunks=(
            "Local",
            " FP8",
            " tensor",
            "-parallel",
            " prefill",
            " streams",
            " tokens",
            " with",
            " sub-15ms",
            " TTFT",
            " and",
            " tight",
            " p99",
            " inter-token",
            " cadence",
            " across",
            " continuous",
            " batches.",
        ),
        base_itl_ms=3.5,
        jitter_pattern_ms=(0.0, 0.3, -0.2, 0.4, 0.1, -0.2, 0.2, 0.0),
    ),
    "cloud-reasoning": SimulationProfile(
        name="cloud-reasoning",
        model="deepseek-r1-cloud",
        wire_format="openai",
        header_delay_ms=5.5,
        prefill_delay_ms=38.0,
        reasoning_chunks=(
            "Let",
            " us",
            " analyze",
            " socket",
            " DNS,",
            " prefill",
            " queue,",
            " reasoning",
            " tokens,",
            " and",
            " decode",
            " jitter.",
        ),
        content_chunks=(
            "Separating",
            " reasoning",
            " duration",
            " from",
            " visible",
            " answer",
            " generation",
            " reveals",
            " the",
            " true",
            " user-perceived",
            " responsiveness",
            " of",
            " frontier",
            " reasoning",
            " APIs.",
        ),
        base_itl_ms=6.8,
        jitter_pattern_ms=(0.0, 1.6, -0.7, 3.1, 0.5, 4.4, -0.9, 2.2),
    ),
    "jittery-edge": SimulationProfile(
        name="jittery-edge",
        model="edge-gateway-sse",
        wire_format="openai",
        header_delay_ms=7.5,
        prefill_delay_ms=50.0,
        reasoning_chunks=(),
        content_chunks=(
            "Shared",
            " multi-tenant",
            " proxy",
            " queues",
            " cause",
            " bursty",
            " token",
            " arrival",
            " and",
            " occasional",
            " KV-cache",
            " preemption",
            " stalls.",
        ),
        base_itl_ms=8.5,
        jitter_pattern_ms=(0.0, 5.5, -2.5, 11.0, 1.0, 16.5),
        stall_indices=(5,),
        stall_duration_ms=265.0,
    ),
}


def _sleep_ms(duration_ms: float) -> None:
    if duration_ms > 0.0:
        time.sleep(duration_ms / 1000.0)


class _ThreadingLoopbackServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class EphemeralSSEServer:
    """Zero-dependency loopback HTTP server simulating OpenAI, Anthropic, Ollama, and Raw SSE."""

    def __init__(
        self,
        default_profile: SimulationProfile | None = None,
        profiles: dict[str, SimulationProfile] | None = None,
        speed_scale: float = 1.0,
    ) -> None:
        base_map = dict(BUILTIN_PROFILES)
        if profiles:
            base_map.update(profiles)
        if speed_scale != 1.0:
            base_map = {k: v.scaled(speed_scale) for k, v in base_map.items()}

        chosen_default = default_profile or base_map["cloud-reasoning"]
        if speed_scale != 1.0 and default_profile is not None:
            chosen_default = default_profile.scaled(speed_scale)

        self._profiles = base_map
        self._default_profile = chosen_default
        self._server: _ThreadingLoopbackServer | None = None
        self._thread: threading.Thread | None = None
        self.last_request_headers: dict[str, str] = {}
        self.last_request_path: str = ""
        self.request_count: int = 0
        self._lock = threading.Lock()

    @property
    def port(self) -> int:
        if self._server is None:
            raise RuntimeError("EphemeralSSEServer is not started.")
        return int(self._server.server_port)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def url_for(self, profile_name: str, suffix: str = "/v1/chat/completions") -> str:
        clean_suffix = suffix if suffix.startswith("/") else f"/{suffix}"
        return f"{self.base_url}/profiles/{profile_name}{clean_suffix}"

    def start(self) -> EphemeralSSEServer:
        if self._server is not None:
            return self

        owner = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                # Keep terminal and test output completely silent.
                return

            def do_GET(self) -> None:
                self._handle_stream()

            def do_POST(self) -> None:
                content_len = int(self.headers.get("Content-Length", "0") or "0")
                if content_len > 0:
                    _ = self.rfile.read(content_len)
                self._handle_stream()

            def _handle_stream(self) -> None:
                with owner._lock:
                    owner.request_count += 1
                    owner.last_request_path = self.path
                    # Store only header names + redacted values so mock server never retains raw keys
                    owner.last_request_headers = {
                        k.lower(): ("[PRESENT]" if "auth" in k.lower() or "key" in k.lower() else v)
                        for k, v in self.headers.items()
                    }

                if self.path.startswith("/error/"):
                    code_str = self.path.split("/error/", 1)[1].split("?", 1)[0]
                    status = int(code_str) if code_str.isdigit() else 500
                    auth_echo = self.headers.get("Authorization", "")
                    err_payload = json.dumps(
                        {
                            "error": {
                                "message": f"Simulated upstream failure ({status}) {auth_echo}".strip(),
                                "type": "simulated_error",
                            }
                        }
                    ).encode("utf-8")
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err_payload)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(err_payload)
                    self.wfile.flush()
                    return

                profile, wire_fmt = owner._resolve_route(self.path)
                _sleep_ms(profile.header_delay_ms)

                content_type = (
                    "application/x-ndjson"
                    if wire_fmt == "ollama"
                    else "text/event-stream; charset=utf-8"
                )
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.flush()

                try:
                    owner._stream_profile(self.wfile.write, self.wfile.flush, profile, wire_fmt)
                except (BrokenPipeError, ConnectionResetError):
                    return

        self._server = _ThreadingLoopbackServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.01},
            name="ttftstat-ephemeral-sse",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> EphemeralSSEServer:
        return self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()

    def _resolve_route(self, raw_path: str) -> tuple[SimulationProfile, WireFormat]:
        path = raw_path.split("?", 1)[0]
        profile = self._default_profile

        if path.startswith("/profiles/"):
            rest = path[len("/profiles/") :]
            prof_name, _, tail = rest.partition("/")
            if prof_name in self._profiles:
                profile = self._profiles[prof_name]
            path = f"/{tail}" if tail else "/"

        if "/v1/messages" in path:
            return (profile, "anthropic")
        if "/api/chat" in path or "/api/generate" in path:
            return (profile, "ollama")
        if path.endswith(("/events", "/sse", "/raw")):
            return (profile, "raw-sse")
        return (profile, profile.wire_format)

    def _stream_profile(
        self,
        write_fn: Callable[[bytes], Any],
        flush_fn: Callable[[], Any],
        profile: SimulationProfile,
        wire_fmt: WireFormat,
    ) -> None:
        def _emit(frame: str) -> None:
            write_fn(frame.encode("utf-8"))
            flush_fn()

        # Optional initial metadata / role frame before KV prefill finishes (true-TTFT verification!)
        if profile.send_empty_role_chunk:
            if wire_fmt == "openai":
                role_obj = {
                    "id": "chatcmpl-sim",
                    "object": "chat.completion.chunk",
                    "model": profile.model,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}],
                }
                _emit(f"data: {json.dumps(role_obj)}\n\n")
            elif wire_fmt == "anthropic":
                start_obj = {
                    "type": "message_start",
                    "message": {"id": "msg_sim", "type": "message", "model": profile.model},
                }
                _emit(f"event: message_start\ndata: {json.dumps(start_obj)}\n\n")

        # Simulate prefill compute wait before first actual token delta
        _sleep_ms(profile.prefill_delay_ms)

        all_steps: list[tuple[Literal["reasoning", "content"], str]] = [
            ("reasoning", tok) for tok in profile.reasoning_chunks
        ] + [("content", tok) for tok in profile.content_chunks]

        jitter_ring = profile.jitter_pattern_ms or (0.0,)

        for idx, (kind, text) in enumerate(all_steps):
            if idx > 0:
                jitter = jitter_ring[idx % len(jitter_ring)]
                delay_ms = max(0.2, profile.base_itl_ms + jitter)
                if idx in profile.stall_indices:
                    delay_ms += profile.stall_duration_ms
                _sleep_ms(delay_ms)

            if wire_fmt == "openai":
                delta_field = "reasoning_content" if kind == "reasoning" else "content"
                chunk_obj = {
                    "id": "chatcmpl-sim",
                    "object": "chat.completion.chunk",
                    "model": profile.model,
                    "choices": [{"index": 0, "delta": {delta_field: text}, "finish_reason": None}],
                }
                _emit(f"data: {json.dumps(chunk_obj)}\n\n")
            elif wire_fmt == "anthropic":
                if kind == "reasoning":
                    ant_obj = {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "thinking_delta", "thinking": text},
                    }
                else:
                    ant_obj = {
                        "type": "content_block_delta",
                        "index": 1,
                        "delta": {"type": "text_delta", "text": text},
                    }
                _emit(f"event: content_block_delta\ndata: {json.dumps(ant_obj)}\n\n")
            elif wire_fmt == "ollama":
                if kind == "reasoning":
                    oll_obj = {
                        "model": profile.model,
                        "message": {"role": "assistant", "content": "", "thinking": text},
                        "done": False,
                    }
                else:
                    oll_obj = {
                        "model": profile.model,
                        "message": {"role": "assistant", "content": text},
                        "done": False,
                    }
                _emit(f"{json.dumps(oll_obj)}\n")
            else:
                _emit(f"event: token\ndata: {text}\n\n")

        # Stream termination frame
        if wire_fmt == "openai":
            _emit("data: [DONE]\n\n")
        elif wire_fmt == "anthropic":
            _emit('event: message_stop\ndata: {"type": "message_stop"}\n\n')
        elif wire_fmt == "ollama":
            _emit(json.dumps({"model": profile.model, "done": True}) + "\n")
