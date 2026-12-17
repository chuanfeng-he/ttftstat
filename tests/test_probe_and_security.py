"""Offline integration tests for nanosecond socket probe, loopback SSE server, and redaction."""

from __future__ import annotations

import pytest

from ttftstat.mock_server import EphemeralSSEServer, SimulationProfile
from ttftstat.models import StreamChunkEvent
from ttftstat.probe import (
    ProbeConfig,
    ProbeError,
    ProbeHTTPError,
    probe_once,
    redact_headers,
    run_benchmark,
    sanitize_url,
    scrub_sensitive_text,
)


def test_probe_loopback_fast_local_openai() -> None:
    with EphemeralSSEServer(speed_scale=0.08) as server:
        events: list[StreamChunkEvent] = []
        cfg = ProbeConfig(url=server.url_for("fast-local"))
        metrics = probe_once(cfg, collect_events=events)

        assert metrics.status_code == 200
        assert metrics.provider == "openai"
        assert metrics.model == "vllm-llama-3.3-70b-fp8"
        assert metrics.has_reasoning is False
        assert metrics.chunk_count == 18
        assert len(events) == 18
        assert metrics.phases.dns_lookup_ms >= 0.0
        assert metrics.phases.tcp_connect_ms >= 0.0
        assert metrics.phases.tls_handshake_ms == 0.0
        assert metrics.phases.ttft_ms >= metrics.phases.http_ttfb_ms
        assert metrics.phases.total_wall_ms >= metrics.phases.ttft_ms
        assert metrics.tokens_per_sec > 0.0


def test_probe_loopback_reasoning_phase_timing() -> None:
    with EphemeralSSEServer(speed_scale=0.08) as server:
        cfg = ProbeConfig(url=server.url_for("cloud-reasoning"))
        summary = run_benchmark(cfg, runs=2, warmup=1, label="reasoning-sim")

        assert len(summary.runs) == 2
        assert summary.has_reasoning is True
        assert summary.mean_reasoning_tokens > 0
        assert summary.mean_content_tokens > 0
        assert summary.median_phases.thinking_duration_ms > 0.0
        assert summary.median_phases.first_content_token_ms is not None
        assert summary.median_phases.first_content_token_ms >= summary.median_phases.ttft_ms


def test_probe_loopback_anthropic_ollama_and_raw_sse_routes() -> None:
    with EphemeralSSEServer(speed_scale=0.06) as server:
        ant = probe_once(ProbeConfig(url=server.url_for("cloud-reasoning", "/v1/messages")))
        assert ant.provider == "anthropic"
        assert ant.has_reasoning is True
        assert ant.content_tokens > 0

        oll = probe_once(ProbeConfig(url=server.url_for("cloud-reasoning", "/api/chat")))
        assert oll.provider == "ollama"
        assert oll.has_reasoning is True
        assert oll.content_tokens > 0

        raw = probe_once(ProbeConfig(url=server.url_for("fast-local", "/events")))
        assert raw.provider == "raw-sse"
        assert raw.chunk_count == 18


def test_probe_stall_detection() -> None:
    stall_prof = SimulationProfile(
        name="mini-stall",
        model="stall-sim",
        header_delay_ms=0.5,
        prefill_delay_ms=1.0,
        content_chunks=("a", "b", "c", "d", "e"),
        base_itl_ms=1.0,
        jitter_pattern_ms=(0.0,),
        stall_indices=(2,),
        stall_duration_ms=35.0,
    )
    with EphemeralSSEServer(default_profile=stall_prof) as server:
        cfg = ProbeConfig(
            url=f"{server.base_url}/v1/chat/completions",
            stall_threshold_ms=20.0,
        )
        metrics = probe_once(cfg)
        assert metrics.stall_count >= 1
        assert metrics.max_stall_ms >= 20.0


def test_security_header_url_and_error_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_secret = "dummy_token_placeholder_00000000"
    monkeypatch.setenv("TTFTSTAT_TEST_KEY", fake_secret)

    raw_hdrs = {
        "Authorization": f"Bearer {fake_secret}",
        "x-api-key": fake_secret,
        "X-Request-Group": "bench-suite",
    }
    redacted = redact_headers(raw_hdrs)
    assert redacted["Authorization"] == "[REDACTED]"
    assert redacted["x-api-key"] == "[REDACTED]"
    assert redacted["X-Request-Group"] == "bench-suite"

    dirty_url = f"https://alice:{fake_secret}@api.example.com/v1/stream?api_key={fake_secret}&mode=fast"
    clean_url = sanitize_url(dirty_url)
    assert fake_secret not in clean_url
    assert "alice" not in clean_url
    assert "api_key=REDACTED" in clean_url
    assert "mode=fast" in clean_url

    assert fake_secret not in scrub_sensitive_text(f"Upstream rejected Bearer {fake_secret}")

    # Verify HTTP 401 error response scrubs echoed Authorization tokens
    with EphemeralSSEServer(speed_scale=0.05) as server:
        err_cfg = ProbeConfig(
            url=f"{server.base_url}/error/401",
            api_key_env="TTFTSTAT_TEST_KEY",
        )
        with pytest.raises(ProbeHTTPError) as exc_info:
            probe_once(err_cfg)
        assert exc_info.value.status_code == 401
        assert fake_secret not in str(exc_info.value)


def test_missing_api_key_env_raises_clean_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("UNSET_CUSTOM_API_ENV", raising=False)
    cfg = ProbeConfig(
        url="http://127.0.0.1:9/v1/chat/completions",
        api_key_env="UNSET_CUSTOM_API_ENV",
    )
    with pytest.raises(ProbeError, match="UNSET_CUSTOM_API_ENV"):
        probe_once(cfg)
