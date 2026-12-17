"""Universal zero-dependency streaming parser for OpenAI, Anthropic, Ollama, and Raw SSE."""

from __future__ import annotations

import contextlib
import json
import math
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import urlsplit

from ttftstat.models import ChunkKind, ProviderName

ResolvedProvider = Literal["openai", "anthropic", "ollama", "raw-sse"]


@dataclass(frozen=True)
class ParsedDelta:
    """Normalized delta extracted from a streaming frame."""

    kind: ChunkKind
    text: str
    estimated_tokens: int
    provider: ResolvedProvider
    model: str | None = None


def estimate_chunk_tokens(text: str) -> int:
    """Estimate subword token count for a single streaming delta without external tokenizers."""
    if not text:
        return 0
    # Single short streaming deltas (" The", " world", "!") typically correspond to 1 BPE token.
    cjk_chars = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff" or "\u3040" <= ch <= "\u30ff")
    ascii_len = len(text) - cjk_chars
    if cjk_chars == 0 and ascii_len <= 5:
        return 1
    est = (ascii_len / 4.0) + (cjk_chars / 1.5)
    return max(1, int(math.ceil(est)))


def infer_provider_from_url(
    url: str,
    requested: ProviderName = "auto",
    has_llm_flags: bool = False,
) -> ResolvedProvider:
    """Infer target streaming protocol from URL path/port and explicit CLI flags."""
    if requested != "auto":
        return requested

    parsed = urlsplit(url)
    path_low = parsed.path.lower()
    host_low = (parsed.hostname or "").lower()
    port = parsed.port

    if "/v1/messages" in path_low or "anthropic.com" in host_low:
        return "anthropic"
    if "/api/chat" in path_low or "/api/generate" in path_low or port == 11434:
        return "ollama"
    if any(
        seg in path_low
        for seg in ("/chat/completions", "/v1/completions", "/v1/responses", "/openai/")
    ):
        return "openai"
    if any(
        host_hint in host_low
        for host_hint in ("openai.com", "deepseek.com", "groq.com", "together.xyz", "openrouter.ai")
    ):
        return "openai"
    if has_llm_flags:
        return "openai"
    if path_low.endswith(("/sse", "/events", "/stream")):
        return "raw-sse"
    return "openai"


def build_request_payload(
    url: str,
    provider: ResolvedProvider,
    model: str | None,
    prompt: str,
    max_tokens: int = 64,
    explicit_method: str | None = None,
    explicit_data: str | None = None,
) -> tuple[str, bytes | None, str]:
    """Construct HTTP method, serialized body bytes, and initial model hint."""
    if explicit_data is not None:
        method = (explicit_method or "POST").upper()
        hint_model = model or "custom"
        with contextlib.suppress(json.JSONDecodeError):
            parsed_body = json.loads(explicit_data)
            if isinstance(parsed_body, dict) and isinstance(parsed_body.get("model"), str):
                hint_model = parsed_body["model"]
        return (method, explicit_data.encode("utf-8"), hint_model)

    if provider == "raw-sse":
        method = (explicit_method or "GET").upper()
        return (method, None, model or "raw-sse")

    method = (explicit_method or "POST").upper()
    if method == "GET":
        return ("GET", None, model or provider)

    path_low = urlsplit(url).path.lower()

    if provider == "anthropic":
        chosen_model = model or "claude-3-7-sonnet-latest"
        payload: dict[str, Any] = {
            "model": chosen_model,
            "max_tokens": max_tokens,
            "stream": True,
            "messages": [{"role": "user", "content": prompt}],
        }
        return (method, json.dumps(payload).encode("utf-8"), chosen_model)

    if provider == "ollama":
        chosen_model = model or "llama3.2"
        if "/api/generate" in path_low:
            payload = {
                "model": chosen_model,
                "prompt": prompt,
                "stream": True,
            }
        else:
            payload = {
                "model": chosen_model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": True,
            }
        return (method, json.dumps(payload).encode("utf-8"), chosen_model)

    # OpenAI / vLLM / SGLang / LiteLLM / DeepSeek compatible format
    chosen_model = model or "gpt-4o-mini"
    if "/v1/responses" in path_low:
        payload = {
            "model": chosen_model,
            "input": prompt,
            "stream": True,
            "max_output_tokens": max_tokens,
        }
    elif "/v1/completions" in path_low and "/chat/completions" not in path_low:
        payload = {
            "model": chosen_model,
            "prompt": prompt,
            "stream": True,
            "max_tokens": max_tokens,
        }
    else:
        payload = {
            "model": chosen_model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "max_tokens": max_tokens,
        }
    return (method, json.dumps(payload).encode("utf-8"), chosen_model)


class StreamingChunkParser:
    """Stateful line-by-line parser supporting OpenAI, Anthropic, Ollama NDJSON, and Raw SSE."""

    def __init__(self, provider: ProviderName = "auto") -> None:
        self._requested_provider: ProviderName = provider
        self._detected_provider: ResolvedProvider | None = (
            None if provider == "auto" else provider
        )
        self._detected_model: str | None = None
        self._event_type: str = ""
        self._data_lines: list[str] = []

    @property
    def detected_provider(self) -> ResolvedProvider:
        return self._detected_provider or "raw-sse"

    @property
    def detected_model(self) -> str | None:
        return self._detected_model

    def feed_line(self, raw_line: str) -> list[ParsedDelta]:
        """Process a single line from an HTTP response stream and return any decoded deltas."""
        line = raw_line.rstrip("\r\n")

        # Empty line dispatches any buffered multi-line SSE event
        if line == "":
            deltas = self._flush_buffered_sse()
            self._event_type = ""
            return deltas

        # SSE comment / keep-alive heartbeat (e.g. ": ping")
        if line.startswith(":"):
            return []

        # SSE event field
        if line.startswith("event:"):
            after = line[6:]
            self._event_type = after[1:].strip() if after.startswith(" ") else after.strip()
            return []

        # SSE metadata fields without token content
        if line.startswith(("id:", "retry:")):
            return []

        # SSE data field
        if line.startswith("data:"):
            after = line[5:]
            payload = after[1:] if after.startswith(" ") else after

            if payload.strip() == "[DONE]":
                out = self._flush_buffered_sse()
                prov: ResolvedProvider = self._detected_provider or "openai"
                out.append(
                    ParsedDelta(
                        kind="done",
                        text="",
                        estimated_tokens=0,
                        provider=prov,
                        model=self._detected_model,
                    )
                )
                self._event_type = ""
                return out

            # Fast-path: self-contained JSON payload on a single SSE data line
            if (
                self._requested_provider != "raw-sse"
                and not self._data_lines
                and payload.lstrip().startswith("{")
                and payload.rstrip().endswith("}")
            ):
                try:
                    obj = json.loads(payload)
                except json.JSONDecodeError:
                    self._data_lines.append(payload)
                    return []
                if isinstance(obj, dict):
                    return self._parse_json_object(obj, self._event_type, raw_fallback=payload)

            self._data_lines.append(payload)
            return []

        # Non-SSE NDJSON stream (e.g. Ollama /api/chat or /api/generate)
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                return []
            if isinstance(obj, dict):
                return self._parse_json_object(obj, event_type="", raw_fallback=stripped)

        return []

    def finish(self) -> list[ParsedDelta]:
        """Flush any remaining buffered SSE lines when the HTTP stream closes."""
        out = self._flush_buffered_sse()
        self._event_type = ""
        return out

    def _flush_buffered_sse(self) -> list[ParsedDelta]:
        if not self._data_lines:
            return []
        joined = "\n".join(self._data_lines)
        self._data_lines.clear()

        if self._requested_provider == "raw-sse":
            self._detected_provider = "raw-sse"
            if not joined:
                return []
            return [
                ParsedDelta(
                    kind="content",
                    text=joined,
                    estimated_tokens=estimate_chunk_tokens(joined),
                    provider="raw-sse",
                    model=None,
                )
            ]

        stripped = joined.strip()
        if stripped == "[DONE]":
            prov: ResolvedProvider = self._detected_provider or "openai"
            return [
                ParsedDelta(
                    kind="done",
                    text="",
                    estimated_tokens=0,
                    provider=prov,
                    model=self._detected_model,
                )
            ]

        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                obj = None
            if isinstance(obj, dict):
                return self._parse_json_object(obj, self._event_type, raw_fallback=joined)

        # Generic non-JSON SSE payload
        self._detected_provider = self._detected_provider or "raw-sse"
        if not joined:
            return []
        return [
            ParsedDelta(
                kind="content",
                text=joined,
                estimated_tokens=estimate_chunk_tokens(joined),
                provider=self._detected_provider,
                model=self._detected_model,
            )
        ]

    def _record_model(self, candidate: Any) -> None:
        if isinstance(candidate, str) and candidate.strip():
            self._detected_model = candidate.strip()

    def _parse_json_object(
        self,
        obj: dict[str, Any],
        event_type: str,
        raw_fallback: str,
    ) -> list[ParsedDelta]:
        self._record_model(obj.get("model"))

        # 1. Anthropic Messages SSE format
        msg_type = obj.get("type")
        if self._requested_provider in ("auto", "anthropic") and (
            msg_type
            in (
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
                "ping",
            )
            or event_type
            in (
                "message_start",
                "content_block_start",
                "content_block_delta",
                "message_stop",
            )
        ):
            self._detected_provider = "anthropic"
            return self._extract_anthropic(obj, msg_type if isinstance(msg_type, str) else event_type)

        # 2. OpenAI Responses API streaming format
        if (
            self._requested_provider in ("auto", "openai")
            and isinstance(msg_type, str)
            and msg_type.startswith("response.")
        ):
            self._detected_provider = "openai"
            return self._extract_openai_responses(obj, msg_type)

        # 3. OpenAI / vLLM / SGLang / LiteLLM / DeepSeek Chat & Completions format
        if self._requested_provider in ("auto", "openai") and isinstance(obj.get("choices"), list):
            self._detected_provider = "openai"
            return self._extract_openai_choices(obj)

        # 4. Ollama NDJSON / SSE format (/api/chat or /api/generate)
        if self._requested_provider in ("auto", "ollama") and (
            "done" in obj
            or "response" in obj
            or (isinstance(obj.get("message"), dict) and "choices" not in obj)
        ):
            self._detected_provider = "ollama"
            return self._extract_ollama(obj)

        # 5. Provider explicitly forced vs auto fallback to Raw SSE
        if self._requested_provider == "auto" and "error" not in obj:
            self._detected_provider = self._detected_provider or "raw-sse"
            return [
                ParsedDelta(
                    kind="content",
                    text=raw_fallback,
                    estimated_tokens=estimate_chunk_tokens(raw_fallback),
                    provider="raw-sse",
                    model=self._detected_model,
                )
            ]

        prov: ResolvedProvider = self._detected_provider or "openai"
        return [
            ParsedDelta(
                kind="meta",
                text="",
                estimated_tokens=0,
                provider=prov,
                model=self._detected_model,
            )
        ]

    def _extract_anthropic(self, obj: dict[str, Any], msg_type: str) -> list[ParsedDelta]:
        if msg_type == "message_start":
            message_obj = obj.get("message")
            if isinstance(message_obj, dict):
                self._record_model(message_obj.get("model"))
            return [
                ParsedDelta(
                    kind="meta",
                    text="",
                    estimated_tokens=0,
                    provider="anthropic",
                    model=self._detected_model,
                )
            ]

        if msg_type == "content_block_start":
            block = obj.get("content_block")
            if isinstance(block, dict):
                b_type = block.get("type")
                if b_type == "thinking" and isinstance(block.get("thinking"), str) and block["thinking"]:
                    txt = block["thinking"]
                    return [
                        ParsedDelta(
                            kind="reasoning",
                            text=txt,
                            estimated_tokens=estimate_chunk_tokens(txt),
                            provider="anthropic",
                            model=self._detected_model,
                        )
                    ]
                if b_type == "text" and isinstance(block.get("text"), str) and block["text"]:
                    txt = block["text"]
                    return [
                        ParsedDelta(
                            kind="content",
                            text=txt,
                            estimated_tokens=estimate_chunk_tokens(txt),
                            provider="anthropic",
                            model=self._detected_model,
                        )
                    ]
            return []

        if msg_type == "content_block_delta":
            delta = obj.get("delta")
            if isinstance(delta, dict):
                d_type = delta.get("type")
                if d_type == "thinking_delta":
                    thinking_txt = delta.get("thinking")
                    if isinstance(thinking_txt, str) and thinking_txt:
                        return [
                            ParsedDelta(
                                kind="reasoning",
                                text=thinking_txt,
                                estimated_tokens=estimate_chunk_tokens(thinking_txt),
                                provider="anthropic",
                                model=self._detected_model,
                            )
                        ]
                elif d_type == "text_delta":
                    content_txt = delta.get("text")
                    if isinstance(content_txt, str) and content_txt:
                        return [
                            ParsedDelta(
                                kind="content",
                                text=content_txt,
                                estimated_tokens=estimate_chunk_tokens(content_txt),
                                provider="anthropic",
                                model=self._detected_model,
                            )
                        ]
            return []

        if msg_type == "message_stop":
            return [
                ParsedDelta(
                    kind="done",
                    text="",
                    estimated_tokens=0,
                    provider="anthropic",
                    model=self._detected_model,
                )
            ]

        return []

    def _extract_openai_responses(self, obj: dict[str, Any], msg_type: str) -> list[ParsedDelta]:
        resp_meta = obj.get("response")
        if isinstance(resp_meta, dict):
            self._record_model(resp_meta.get("model"))

        if msg_type in (
            "response.reasoning_summary_text.delta",
            "response.reasoning_text.delta",
        ):
            delta_txt = obj.get("delta")
            if isinstance(delta_txt, str) and delta_txt:
                return [
                    ParsedDelta(
                        kind="reasoning",
                        text=delta_txt,
                        estimated_tokens=estimate_chunk_tokens(delta_txt),
                        provider="openai",
                        model=self._detected_model,
                    )
                ]
        elif msg_type == "response.output_text.delta":
            delta_txt = obj.get("delta")
            if isinstance(delta_txt, str) and delta_txt:
                return [
                    ParsedDelta(
                        kind="content",
                        text=delta_txt,
                        estimated_tokens=estimate_chunk_tokens(delta_txt),
                        provider="openai",
                        model=self._detected_model,
                    )
                ]
        elif msg_type == "response.completed":
            return [
                ParsedDelta(
                    kind="done",
                    text="",
                    estimated_tokens=0,
                    provider="openai",
                    model=self._detected_model,
                )
            ]
        return []

    def _extract_openai_choices(self, obj: dict[str, Any]) -> list[ParsedDelta]:
        choices = obj.get("choices")
        if not isinstance(choices, list) or not choices:
            return [
                ParsedDelta(
                    kind="meta",
                    text="",
                    estimated_tokens=0,
                    provider="openai",
                    model=self._detected_model,
                )
            ]

        deltas: list[ParsedDelta] = []
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if isinstance(delta, dict):
                for r_key in ("reasoning_content", "reasoning", "thinking"):
                    r_val = delta.get(r_key)
                    if isinstance(r_val, str) and r_val:
                        deltas.append(
                            ParsedDelta(
                                kind="reasoning",
                                text=r_val,
                                estimated_tokens=estimate_chunk_tokens(r_val),
                                provider="openai",
                                model=self._detected_model,
                            )
                        )
                        break
                c_val = delta.get("content")
                if isinstance(c_val, str) and c_val:
                    deltas.append(
                        ParsedDelta(
                            kind="content",
                            text=c_val,
                            estimated_tokens=estimate_chunk_tokens(c_val),
                            provider="openai",
                            model=self._detected_model,
                        )
                    )
            else:
                legacy_text = choice.get("text")
                if isinstance(legacy_text, str) and legacy_text:
                    deltas.append(
                        ParsedDelta(
                            kind="content",
                            text=legacy_text,
                            estimated_tokens=estimate_chunk_tokens(legacy_text),
                            provider="openai",
                            model=self._detected_model,
                        )
                    )

        if not deltas:
            return [
                ParsedDelta(
                    kind="meta",
                    text="",
                    estimated_tokens=0,
                    provider="openai",
                    model=self._detected_model,
                )
            ]
        return deltas

    def _extract_ollama(self, obj: dict[str, Any]) -> list[ParsedDelta]:
        deltas: list[ParsedDelta] = []

        thinking_top = obj.get("thinking")
        if isinstance(thinking_top, str) and thinking_top:
            deltas.append(
                ParsedDelta(
                    kind="reasoning",
                    text=thinking_top,
                    estimated_tokens=estimate_chunk_tokens(thinking_top),
                    provider="ollama",
                    model=self._detected_model,
                )
            )

        msg = obj.get("message")
        if isinstance(msg, dict):
            msg_thinking = msg.get("thinking")
            if isinstance(msg_thinking, str) and msg_thinking:
                deltas.append(
                    ParsedDelta(
                        kind="reasoning",
                        text=msg_thinking,
                        estimated_tokens=estimate_chunk_tokens(msg_thinking),
                        provider="ollama",
                        model=self._detected_model,
                    )
                )
            msg_content = msg.get("content")
            if isinstance(msg_content, str) and msg_content:
                deltas.append(
                    ParsedDelta(
                        kind="content",
                        text=msg_content,
                        estimated_tokens=estimate_chunk_tokens(msg_content),
                        provider="ollama",
                        model=self._detected_model,
                    )
                )

        gen_resp = obj.get("response")
        if isinstance(gen_resp, str) and gen_resp:
            deltas.append(
                ParsedDelta(
                    kind="content",
                    text=gen_resp,
                    estimated_tokens=estimate_chunk_tokens(gen_resp),
                    provider="ollama",
                    model=self._detected_model,
                )
            )

        if obj.get("done") is True:
            deltas.append(
                ParsedDelta(
                    kind="done",
                    text="",
                    estimated_tokens=0,
                    provider="ollama",
                    model=self._detected_model,
                )
            )

        return deltas
