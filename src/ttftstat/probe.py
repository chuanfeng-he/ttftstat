"""Nanosecond-precision socket, TLS, HTTP TTFB, and SSE streaming latency probe."""

from __future__ import annotations

import contextlib
import http.client
import os
import re
import socket
import ssl
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from ttftstat.models import (
    BenchmarkSummary,
    LatencyPercentiles,
    PhaseTimings,
    ProviderName,
    RunMetrics,
    StreamChunkEvent,
)
from ttftstat.sse_parsers import (
    ResolvedProvider,
    StreamingChunkParser,
    build_request_payload,
    infer_provider_from_url,
)

SENSITIVE_HEADER_NAMES: frozenset[str] = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "x-api-key",
        "api-key",
        "x-goog-api-key",
        "cookie",
        "set-cookie",
        "x-auth-token",
        "x-access-token",
    }
)

SENSITIVE_QUERY_KEYS: frozenset[str] = frozenset(
    {
        "key",
        "api_key",
        "apikey",
        "token",
        "access_token",
        "auth",
        "secret",
        "password",
        "sig",
        "signature",
    }
)

_BEARER_SCRUB_RE = re.compile(
    r"(?i)\b(Bearer\s+)[A-Za-z0-9._~+/=-]{6,}|"
    r"\b(sk-[A-Za-z0-9_-]{12,})\b"
)


class ProbeError(RuntimeError):
    """Base error raised when an HTTP or socket streaming probe fails."""


class ProbeHTTPError(ProbeError):
    """Raised when the target endpoint responds with an HTTP 4xx/5xx status code."""

    def __init__(self, status_code: int, reason: str, body_preview: str) -> None:
        self.status_code = status_code
        self.reason = reason
        self.body_preview = scrub_sensitive_text(body_preview)
        detail = f": {self.body_preview}" if self.body_preview else ""
        super().__init__(f"HTTP {status_code} {reason}{detail}")


def scrub_sensitive_text(text: str) -> str:
    """Scrub bearer tokens or API key patterns from error messages before surfacing."""
    if not text:
        return ""
    cleaned = _BEARER_SCRUB_RE.sub(
        lambda m: f"{m.group(1)}[REDACTED]" if m.group(1) else "[REDACTED_KEY]",
        text,
    )
    return cleaned.strip()


def is_sensitive_header(header_name: str) -> bool:
    """Return True if an HTTP header carries credentials or session secrets."""
    low = header_name.strip().lower()
    if low in SENSITIVE_HEADER_NAMES:
        return True
    return any(tok in low for tok in ("secret", "token", "api-key", "apikey", "password", "auth"))


def redact_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Return a copy of headers with all sensitive credential values masked."""
    redacted: dict[str, str] = {}
    for key, val in headers.items():
        redacted[key] = "[REDACTED]" if is_sensitive_header(key) else val
    return redacted


def sanitize_url(url: str) -> str:
    """Strip URL userinfo credentials and mask sensitive query parameters for reports."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{parts.port}" if parts.port else host

    if parts.query:
        pairs = parse_qsl(parts.query, keep_blank_values=True)
        masked_pairs = [
            (k, "REDACTED" if k.lower() in SENSITIVE_QUERY_KEYS else v)
            for k, v in pairs
        ]
        safe_query = urlencode(masked_pairs)
    else:
        safe_query = ""

    return urlunsplit((parts.scheme, netloc, parts.path or "/", safe_query, ""))


@dataclass(frozen=True)
class ProbeConfig:
    """Configuration for probing a single streaming HTTP/SSE endpoint."""

    url: str
    provider: ProviderName = "auto"
    model: str | None = None
    prompt: str = "Explain kv-cache prefill vs decode latency in two concise sentences."
    max_tokens: int = 64
    api_key_env: str | None = None
    headers: Mapping[str, str] = field(default_factory=dict)
    method: str | None = None
    data: str | None = None
    stall_threshold_ms: float = 250.0
    timeout_sec: float = 30.0
    ssl_context: ssl.SSLContext | None = None

    def safe_headers_preview(self) -> dict[str, str]:
        """Return redacted custom headers safe for diagnostic inspection."""
        return redact_headers(self.headers)


class _PreconnectedHTTPConnection(http.client.HTTPConnection):
    """HTTPConnection wrapper using an already-connected (and optionally TLS-wrapped) socket."""

    def __init__(self, host: str, port: int, preconnected_sock: socket.socket, timeout: float) -> None:
        super().__init__(host=host, port=port, timeout=timeout)
        self.sock = preconnected_sock

    def connect(self) -> None:
        # Socket is already connected by probe_once so DNS/TCP/TLS timings remain isolated.
        if self.sock is None:
            raise ProbeError("Preconnected socket was unexpectedly closed before request write.")


def _resolve_secret_headers(
    provider: ResolvedProvider,
    api_key_env: str | None,
    user_headers: Mapping[str, str],
) -> dict[str, str]:
    """Populate transient in-memory auth headers from environment variables when needed."""
    existing_lower = {k.lower() for k in user_headers}
    transient: dict[str, str] = {}

    if api_key_env:
        token = os.environ.get(api_key_env, "").strip()
        if not token:
            raise ProbeError(
                f"Environment variable '{api_key_env}' specified by --api-key-env is empty or unset."
            )
        if provider == "anthropic":
            if "x-api-key" not in existing_lower:
                transient["x-api-key"] = token
            if "anthropic-version" not in existing_lower:
                transient["anthropic-version"] = "2023-06-01"
        elif "authorization" not in existing_lower:
            transient["Authorization"] = f"Bearer {token}"
        return transient

    if provider == "anthropic":
        if "anthropic-version" not in existing_lower:
            transient["anthropic-version"] = "2023-06-01"
        if "x-api-key" not in existing_lower and "authorization" not in existing_lower:
            ant_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
            if ant_key:
                transient["x-api-key"] = ant_key
    elif provider == "openai" and "authorization" not in existing_lower:
        oai_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if oai_key:
            transient["Authorization"] = f"Bearer {oai_key}"

    return transient


def probe_once(
    config: ProbeConfig,
    run_index: int = 1,
    collect_events: list[StreamChunkEvent] | None = None,
) -> RunMetrics:
    """Execute one streaming HTTP probe and return nanosecond-derived latency metrics."""
    parsed = urlsplit(config.url)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ProbeError(f"Unsupported URL scheme '{parsed.scheme}'. Expected http:// or https://.")

    host = parsed.hostname
    if not host:
        raise ProbeError("Target URL is missing a valid hostname.")

    is_tls = scheme == "https"
    port = parsed.port or (443 if is_tls else 80)
    target_path = parsed.path or "/"
    if parsed.query:
        target_path = f"{target_path}?{parsed.query}"

    has_llm_flags = bool(config.model or config.data)
    resolved_provider = infer_provider_from_url(
        config.url,
        requested=config.provider,
        has_llm_flags=has_llm_flags,
    )
    method, body_bytes, model_hint = build_request_payload(
        url=config.url,
        provider=resolved_provider,
        model=config.model,
        prompt=config.prompt,
        max_tokens=config.max_tokens,
        explicit_method=config.method,
        explicit_data=config.data,
    )

    # Assemble outbound request headers purely in local frame; never persisted to RunMetrics
    outbound_headers: dict[str, str] = {
        "User-Agent": "ttftstat/0.1.0",
        "Accept": "text/event-stream, application/x-ndjson, application/json",
        "Cache-Control": "no-cache",
        "Connection": "close",
    }
    if body_bytes is not None:
        outbound_headers["Content-Type"] = "application/json"
        outbound_headers["Content-Length"] = str(len(body_bytes))

    outbound_headers.update(_resolve_secret_headers(resolved_provider, config.api_key_env, config.headers))
    for u_key, u_val in config.headers.items():
        outbound_headers[u_key] = u_val

    endpoint_display = sanitize_url(config.url)

    # Phase 1: DNS Resolution
    t0_ns = time.perf_counter_ns()
    try:
        addr_infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ProbeError(f"DNS lookup failed for {host}:{port}: {exc}") from exc
    if not addr_infos:
        raise ProbeError(f"DNS lookup returned no addresses for {host}:{port}.")
    t_dns_ns = time.perf_counter_ns()

    # Phase 2: TCP Connect
    af, socktype, proto, _, sockaddr = addr_infos[0]
    raw_sock = socket.socket(af, socktype, proto)
    raw_sock.settimeout(config.timeout_sec)
    with contextlib.suppress(OSError):
        raw_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    active_sock: socket.socket = raw_sock
    conn: _PreconnectedHTTPConnection | None = None
    try:
        try:
            raw_sock.connect(sockaddr)
        except OSError as exc:
            raise ProbeError(f"TCP connect failed to {host}:{port}: {exc}") from exc
        t_tcp_ns = time.perf_counter_ns()

        # Phase 3: TLS Handshake (if https://)
        if is_tls:
            ssl_ctx = config.ssl_context or ssl.create_default_context()
            try:
                active_sock = ssl_ctx.wrap_socket(raw_sock, server_hostname=host)
            except ssl.SSLError as exc:
                raise ProbeError(f"TLS handshake failed with {host}:{port}: {exc}") from exc
            t_tls_ns = time.perf_counter_ns()
        else:
            t_tls_ns = t_tcp_ns

        # Phase 4: Send HTTP Request & Measure Headers TTFB
        conn = _PreconnectedHTTPConnection(
            host=host,
            port=port,
            preconnected_sock=active_sock,
            timeout=config.timeout_sec,
        )
        try:
            conn.request(method, target_path, body=body_bytes, headers=outbound_headers)
            t_req_sent_ns = time.perf_counter_ns()
            resp = conn.getresponse()
            t_headers_ns = time.perf_counter_ns()
        except (http.client.HTTPException, OSError) as exc:
            raise ProbeError(f"HTTP request failed for {endpoint_display}: {scrub_sensitive_text(str(exc))}") from exc
        finally:
            outbound_headers.clear()

        status_code = resp.status
        if status_code >= 400:
            err_bytes = resp.read(512)
            preview = err_bytes.decode("utf-8", errors="replace").replace("\n", " ")[:240]
            raise ProbeHTTPError(status_code=status_code, reason=resp.reason, body_preview=preview)

        # Phase 5: Stream SSE / NDJSON lines with nanosecond arrival timestamps
        parser = StreamingChunkParser(provider=config.provider)
        first_token_ns: int | None = None
        prev_token_ns: int | None = None
        first_reasoning_ns: int | None = None
        last_reasoning_ns: int | None = None
        first_content_ns: int | None = None
        stream_done_ns: int | None = None

        itl_samples_ms: list[float] = []
        reasoning_tokens = 0
        content_tokens = 0
        chunk_count = 0
        total_bytes = 0
        event_idx = 0

        while True:
            raw_line = resp.readline()
            if not raw_line:
                eof_ns = time.perf_counter_ns()
                trailing = parser.finish()
                for delta in trailing:
                    if delta.kind in ("reasoning", "content"):
                        chunk_count += 1
                        if first_token_ns is None:
                            first_token_ns = eof_ns
                            inter_ms = 0.0
                        else:
                            assert prev_token_ns is not None
                            inter_ms = (eof_ns - prev_token_ns) / 1_000_000.0
                            itl_samples_ms.append(inter_ms)
                        prev_token_ns = eof_ns
                        if delta.kind == "reasoning":
                            if first_reasoning_ns is None:
                                first_reasoning_ns = eof_ns
                            last_reasoning_ns = eof_ns
                            reasoning_tokens += delta.estimated_tokens
                        else:
                            if first_content_ns is None:
                                first_content_ns = eof_ns
                            content_tokens += delta.estimated_tokens
                        if collect_events is not None:
                            event_idx += 1
                            collect_events.append(
                                StreamChunkEvent(
                                    index=event_idx,
                                    arrival_ns=eof_ns - t0_ns,
                                    inter_chunk_ms=inter_ms,
                                    kind=delta.kind,
                                    text=delta.text,
                                    estimated_tokens=delta.estimated_tokens,
                                    raw_bytes=0,
                                    model=delta.model,
                                )
                            )
                if stream_done_ns is None:
                    stream_done_ns = eof_ns
                break

            line_arrival_ns = time.perf_counter_ns()
            line_byte_len = len(raw_line)
            total_bytes += line_byte_len
            decoded_line = raw_line.decode("utf-8", errors="replace")
            deltas = parser.feed_line(decoded_line)

            saw_done = False
            for delta in deltas:
                if delta.kind in ("reasoning", "content"):
                    chunk_count += 1
                    if first_token_ns is None:
                        first_token_ns = line_arrival_ns
                        inter_ms = 0.0
                    else:
                        assert prev_token_ns is not None
                        inter_ms = (line_arrival_ns - prev_token_ns) / 1_000_000.0
                        itl_samples_ms.append(inter_ms)
                    prev_token_ns = line_arrival_ns

                    if delta.kind == "reasoning":
                        if first_reasoning_ns is None:
                            first_reasoning_ns = line_arrival_ns
                        last_reasoning_ns = line_arrival_ns
                        reasoning_tokens += delta.estimated_tokens
                    else:
                        if first_content_ns is None:
                            first_content_ns = line_arrival_ns
                        content_tokens += delta.estimated_tokens

                    if collect_events is not None:
                        event_idx += 1
                        collect_events.append(
                            StreamChunkEvent(
                                index=event_idx,
                                arrival_ns=line_arrival_ns - t0_ns,
                                inter_chunk_ms=inter_ms,
                                kind=delta.kind,
                                text=delta.text,
                                estimated_tokens=delta.estimated_tokens,
                                raw_bytes=line_byte_len,
                                model=delta.model,
                            )
                        )
                elif delta.kind == "done":
                    stream_done_ns = line_arrival_ns
                    saw_done = True

            if saw_done:
                break

        t_end_ns = stream_done_ns if stream_done_ns is not None else time.perf_counter_ns()

    finally:
        with contextlib.suppress(OSError):
            if conn is not None:
                conn.close()
            else:
                active_sock.close()

    # Compute deterministic phase breakdown in milliseconds
    dns_lookup_ms = max(0.0, (t_dns_ns - t0_ns) / 1_000_000.0)
    tcp_connect_ms = max(0.0, (t_tcp_ns - t_dns_ns) / 1_000_000.0)
    tls_handshake_ms = max(0.0, (t_tls_ns - t_tcp_ns) / 1_000_000.0) if is_tls else 0.0
    server_wait_ms = max(0.0, (t_headers_ns - t_req_sent_ns) / 1_000_000.0)
    http_ttfb_ms = max(0.0, (t_headers_ns - t0_ns) / 1_000_000.0)
    total_wall_ms = max(http_ttfb_ms, (t_end_ns - t0_ns) / 1_000_000.0)

    if first_token_ns is not None:
        ttft_ms = max(http_ttfb_ms, (first_token_ns - t0_ns) / 1_000_000.0)
        prefill_wait_ms = max(0.0, (first_token_ns - t_headers_ns) / 1_000_000.0)
    else:
        ttft_ms = total_wall_ms
        prefill_wait_ms = max(0.0, total_wall_ms - http_ttfb_ms)

    first_content_token_ms = (
        max(ttft_ms, (first_content_ns - t0_ns) / 1_000_000.0)
        if first_content_ns is not None
        else None
    )

    if first_reasoning_ns is not None:
        thinking_end_ns = (
            first_content_ns
            if first_content_ns is not None
            else (last_reasoning_ns or first_reasoning_ns)
        )
        thinking_duration_ms = max(0.0, (thinking_end_ns - first_reasoning_ns) / 1_000_000.0)
    else:
        thinking_duration_ms = 0.0

    if first_content_ns is not None:
        content_duration_ms = max(0.0, (t_end_ns - first_content_ns) / 1_000_000.0)
    else:
        content_duration_ms = 0.0

    phases = PhaseTimings(
        dns_lookup_ms=dns_lookup_ms,
        tcp_connect_ms=tcp_connect_ms,
        tls_handshake_ms=tls_handshake_ms,
        server_wait_ms=server_wait_ms,
        http_ttfb_ms=http_ttfb_ms,
        prefill_wait_ms=prefill_wait_ms,
        ttft_ms=ttft_ms,
        first_content_token_ms=first_content_token_ms,
        thinking_duration_ms=thinking_duration_ms,
        content_duration_ms=content_duration_ms,
        total_wall_ms=total_wall_ms,
    )

    estimated_tokens = reasoning_tokens + content_tokens
    wall_sec = total_wall_ms / 1000.0
    tokens_per_sec = (estimated_tokens / wall_sec) if wall_sec > 0.0 else 0.0

    decode_window_sec = max(0.0, (total_wall_ms - ttft_ms) / 1000.0)
    decode_tokens = max(0, estimated_tokens - 1)
    decode_tokens_per_sec = (
        (decode_tokens / decode_window_sec)
        if decode_window_sec > 1e-6 and decode_tokens > 0
        else tokens_per_sec
    )

    stalls = [s for s in itl_samples_ms if s > config.stall_threshold_ms]
    stall_count = len(stalls)
    max_stall_ms = max(itl_samples_ms, default=0.0)

    final_provider = (
        parser.detected_provider if config.provider == "auto" and chunk_count > 0 else resolved_provider
    )
    final_model = config.model or parser.detected_model or model_hint

    return RunMetrics(
        run_index=run_index,
        status_code=status_code,
        provider=final_provider,
        model=final_model,
        endpoint_display=endpoint_display,
        is_tls=is_tls,
        phases=phases,
        itl=LatencyPercentiles.from_samples(itl_samples_ms),
        itl_samples_ms=tuple(itl_samples_ms),
        chunk_count=chunk_count,
        reasoning_tokens=reasoning_tokens,
        content_tokens=content_tokens,
        estimated_tokens=estimated_tokens,
        total_bytes=total_bytes,
        tokens_per_sec=tokens_per_sec,
        decode_tokens_per_sec=decode_tokens_per_sec,
        stall_threshold_ms=config.stall_threshold_ms,
        stall_count=stall_count,
        max_stall_ms=max_stall_ms,
        has_reasoning=reasoning_tokens > 0,
    )


def run_benchmark(
    config: ProbeConfig,
    runs: int = 1,
    warmup: int = 0,
    label: str | None = None,
    on_run_complete: Callable[[RunMetrics, int], None] | None = None,
) -> BenchmarkSummary:
    """Execute optional warmup iterations followed by N measured streaming runs."""
    if runs < 1:
        raise ValueError("runs must be >= 1")
    if warmup < 0:
        raise ValueError("warmup must be >= 0")

    for _ in range(warmup):
        probe_once(config, run_index=0)

    results: list[RunMetrics] = []
    for idx in range(1, runs + 1):
        metrics = probe_once(config, run_index=idx)
        results.append(metrics)
        if on_run_complete is not None:
            on_run_complete(metrics, runs)

    return BenchmarkSummary.from_runs(results, label=label)
