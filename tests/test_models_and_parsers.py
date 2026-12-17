"""Unit tests for statistical models and universal streaming chunk parsers."""

from __future__ import annotations

import json

import pytest

from ttftstat.models import BenchmarkSummary, ComparisonResult, LatencyPercentiles
from ttftstat.sse_parsers import (
    StreamingChunkParser,
    build_request_payload,
    estimate_chunk_tokens,
    infer_provider_from_url,
)


def test_latency_percentiles_empty_and_single() -> None:
    empty = LatencyPercentiles.from_samples([])
    assert empty.count == 0
    assert empty.p50_ms == 0.0
    assert empty.stdev_ms == 0.0

    single = LatencyPercentiles.from_samples([12.5])
    assert single.count == 1
    assert single.min_ms == 12.5
    assert single.p50_ms == 12.5
    assert single.p99_ms == 12.5
    assert single.stdev_ms == 0.0


def test_latency_percentiles_known_distribution() -> None:
    samples = [float(i) for i in range(1, 101)]
    stats = LatencyPercentiles.from_samples(samples)
    assert stats.count == 100
    assert stats.min_ms == 1.0
    assert stats.max_ms == 100.0
    assert stats.p50_ms == pytest.approx(50.5)
    assert stats.p90_ms == pytest.approx(90.1)
    assert stats.p95_ms == pytest.approx(95.05)
    assert stats.p99_ms == pytest.approx(99.01)
    assert stats.mean_ms == pytest.approx(50.5)
    assert stats.stdev_ms > 28.0


def test_benchmark_summary_requires_non_empty_runs() -> None:
    with pytest.raises(ValueError, match="at least one"):
        BenchmarkSummary.from_runs([])


def test_openai_sse_content_and_reasoning_parser() -> None:
    parser = StreamingChunkParser(provider="auto")

    # Initial empty role chunk must emit meta (0 tokens) so TTFT waits for real token delta
    role_frame = (
        'data: {"id":"1","model":"deepseek-r1","choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}'
    )
    role_deltas = parser.feed_line(role_frame)
    assert len(role_deltas) == 1
    assert role_deltas[0].kind == "meta"
    assert role_deltas[0].estimated_tokens == 0
    assert parser.detected_model == "deepseek-r1"

    think_frame = (
        'data: {"id":"1","choices":[{"index":0,"delta":{"reasoning_content":"Step 1"}}]}'
    )
    think_deltas = parser.feed_line(think_frame)
    assert len(think_deltas) == 1
    assert think_deltas[0].kind == "reasoning"
    assert think_deltas[0].text == "Step 1"
    assert think_deltas[0].provider == "openai"

    ans_frame = 'data: {"id":"1","choices":[{"index":0,"delta":{"content":"42"}}]}'
    ans_deltas = parser.feed_line(ans_frame)
    assert len(ans_deltas) == 1
    assert ans_deltas[0].kind == "content"
    assert ans_deltas[0].text == "42"

    done_deltas = parser.feed_line("data: [DONE]")
    assert len(done_deltas) == 1
    assert done_deltas[0].kind == "done"


def test_openai_responses_api_and_legacy_completions() -> None:
    parser = StreamingChunkParser(provider="openai")
    r1 = parser.feed_line('data: {"type":"response.reasoning_summary_text.delta","delta":"Plan"}')
    assert len(r1) == 1 and r1[0].kind == "reasoning"

    r2 = parser.feed_line('data: {"type":"response.output_text.delta","delta":"Output"}')
    assert len(r2) == 1 and r2[0].kind == "content"

    r3 = parser.feed_line('data: {"choices":[{"text":" legacy"}]}')
    assert len(r3) == 1 and r3[0].kind == "content" and r3[0].text == " legacy"

    r4 = parser.feed_line('data: {"type":"response.completed"}')
    assert len(r4) == 1 and r4[0].kind == "done"


def test_anthropic_messages_sse_thinking_and_text_deltas() -> None:
    parser = StreamingChunkParser(provider="auto")

    assert parser.feed_line("event: message_start") == []
    start = parser.feed_line(
        'data: {"type":"message_start","message":{"model":"claude-3-7-sonnet"}}'
    )
    assert len(start) == 1 and start[0].kind == "meta"
    assert parser.detected_provider == "anthropic"
    assert parser.detected_model == "claude-3-7-sonnet"

    assert parser.feed_line("event: content_block_delta") == []
    think = parser.feed_line(
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Analyzing..."}}'
    )
    assert len(think) == 1
    assert think[0].kind == "reasoning"
    assert think[0].text == "Analyzing..."

    text = parser.feed_line(
        'data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Answer"}}'
    )
    assert len(text) == 1
    assert text[0].kind == "content"
    assert text[0].text == "Answer"

    stop = parser.feed_line('data: {"type":"message_stop"}')
    assert len(stop) == 1 and stop[0].kind == "done"


def test_ollama_ndjson_chat_and_generate_streams() -> None:
    parser = StreamingChunkParser(provider="auto")
    d1 = parser.feed_line(
        '{"model":"qwen3:8b","message":{"role":"assistant","thinking":"Hmm","content":""},"done":false}'
    )
    assert len(d1) == 1
    assert d1[0].kind == "reasoning"
    assert parser.detected_provider == "ollama"
    assert parser.detected_model == "qwen3:8b"

    d2 = parser.feed_line('{"model":"qwen3:8b","response":"Hello","done":false}')
    assert len(d2) == 1 and d2[0].kind == "content" and d2[0].text == "Hello"

    d3 = parser.feed_line('{"model":"qwen3:8b","done":true}')
    assert len(d3) == 1 and d3[0].kind == "done"


def test_raw_sse_multiline_and_leading_whitespace() -> None:
    parser = StreamingChunkParser(provider="raw-sse")
    assert parser.feed_line(": heartbeat comment") == []
    assert parser.feed_line("event: custom") == []
    assert parser.feed_line("data:  leading-space") == []
    assert parser.feed_line("data: second-line") == []

    flushed = parser.feed_line("")
    assert len(flushed) == 1
    assert flushed[0].kind == "content"
    assert flushed[0].text == " leading-space\nsecond-line"
    assert flushed[0].provider == "raw-sse"


def test_infer_provider_and_payload_builder() -> None:
    assert infer_provider_from_url("https://api.anthropic.com/v1/messages") == "anthropic"
    assert infer_provider_from_url("http://127.0.0.1:11434/api/chat") == "ollama"
    assert infer_provider_from_url("http://127.0.0.1:8000/v1/chat/completions") == "openai"
    assert infer_provider_from_url("https://stream.example.com/events") == "raw-sse"

    method, body, model = build_request_payload(
        "https://api.anthropic.com/v1/messages",
        provider="anthropic",
        model="claude-sonnet-4-0",
        prompt="Hi",
        max_tokens=32,
    )
    assert method == "POST"
    assert model == "claude-sonnet-4-0"
    assert body is not None
    decoded = json.loads(body.decode("utf-8"))
    assert decoded["stream"] is True
    assert decoded["max_tokens"] == 32


def test_estimate_chunk_tokens_ascii_and_cjk() -> None:
    assert estimate_chunk_tokens("") == 0
    assert estimate_chunk_tokens(" word") == 1
    assert estimate_chunk_tokens("Hello world, streaming tokens!") >= 6
    assert estimate_chunk_tokens("流式推理延迟基准测试") >= 6


def test_comparison_result_mixed_winners_headline() -> None:
    # Verify ComparisonResult headline when one target wins TTFT and the other wins tok/s
    from ttftstat.models import PhaseTimings, RunMetrics

    fast_ttft_phases = PhaseTimings(
        dns_lookup_ms=0.1,
        tcp_connect_ms=0.1,
        tls_handshake_ms=0.0,
        server_wait_ms=2.0,
        http_ttfb_ms=2.2,
        prefill_wait_ms=5.0,
        ttft_ms=7.2,
        first_content_token_ms=7.2,
        thinking_duration_ms=0.0,
        content_duration_ms=200.0,
        total_wall_ms=207.2,
    )
    high_tps_phases = PhaseTimings(
        dns_lookup_ms=0.1,
        tcp_connect_ms=0.1,
        tls_handshake_ms=0.0,
        server_wait_ms=5.0,
        http_ttfb_ms=5.2,
        prefill_wait_ms=35.0,
        ttft_ms=40.2,
        first_content_token_ms=40.2,
        thinking_duration_ms=0.0,
        content_duration_ms=40.0,
        total_wall_ms=80.2,
    )
    r_edge = RunMetrics(
        run_index=1,
        status_code=200,
        provider="openai",
        model="edge-small",
        endpoint_display="http://127.0.0.1:8001/v1/chat/completions",
        is_tls=False,
        phases=fast_ttft_phases,
        itl=LatencyPercentiles.from_samples([20.0, 20.0]),
        itl_samples_ms=(20.0, 20.0),
        chunk_count=10,
        reasoning_tokens=0,
        content_tokens=10,
        estimated_tokens=10,
        total_bytes=400,
        tokens_per_sec=48.0,
        decode_tokens_per_sec=50.0,
        stall_threshold_ms=250.0,
        stall_count=0,
        max_stall_ms=20.0,
        has_reasoning=False,
    )
    r_gpu = RunMetrics(
        run_index=1,
        status_code=200,
        provider="openai",
        model="gpu-batch",
        endpoint_display="http://127.0.0.1:8002/v1/chat/completions",
        is_tls=False,
        phases=high_tps_phases,
        itl=LatencyPercentiles.from_samples([2.0, 2.0]),
        itl_samples_ms=(2.0, 2.0),
        chunk_count=20,
        reasoning_tokens=0,
        content_tokens=30,
        estimated_tokens=30,
        total_bytes=900,
        tokens_per_sec=374.0,
        decode_tokens_per_sec=725.0,
        stall_threshold_ms=250.0,
        stall_count=0,
        max_stall_ms=2.0,
        has_reasoning=False,
    )
    sum_edge = BenchmarkSummary.from_runs([r_edge], label="edge-small")
    sum_gpu = BenchmarkSummary.from_runs([r_gpu], label="gpu-batch")
    comp = ComparisonResult.from_summaries(sum_edge, sum_gpu)
    assert comp.ttft_winner == "edge-small"
    assert comp.throughput_winner == "gpu-batch"
    assert "while" in comp.headline
