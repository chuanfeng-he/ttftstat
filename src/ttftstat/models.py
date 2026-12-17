"""Core data models and statistical aggregators for ttftstat."""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

ProviderName = Literal["auto", "openai", "anthropic", "ollama", "raw-sse"]
ChunkKind = Literal["reasoning", "content", "meta", "done"]


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0..100) over pre-sorted samples."""
    count = len(sorted_vals)
    if count == 0:
        return 0.0
    if count == 1:
        return float(sorted_vals[0])
    rank = (pct / 100.0) * (count - 1)
    low_idx = int(math.floor(rank))
    high_idx = int(math.ceil(rank))
    if low_idx == high_idx:
        return float(sorted_vals[low_idx])
    weight = rank - low_idx
    return float(sorted_vals[low_idx] * (1.0 - weight) + sorted_vals[high_idx] * weight)


def _round_ms(val: float) -> float:
    return round(val, 3)


@dataclass(frozen=True)
class StreamChunkEvent:
    """Single parsed event or token delta emitted from an SSE or NDJSON stream."""

    index: int
    arrival_ns: int
    inter_chunk_ms: float
    kind: ChunkKind
    text: str
    estimated_tokens: int
    raw_bytes: int
    model: str | None = None


@dataclass(frozen=True)
class PhaseTimings:
    """Socket-to-stream lifecycle breakdown in milliseconds."""

    dns_lookup_ms: float
    tcp_connect_ms: float
    tls_handshake_ms: float
    server_wait_ms: float
    http_ttfb_ms: float
    prefill_wait_ms: float
    ttft_ms: float
    first_content_token_ms: float | None
    thinking_duration_ms: float
    content_duration_ms: float
    total_wall_ms: float

    def to_dict(self) -> dict[str, float | None]:
        return {
            "dns_lookup_ms": _round_ms(self.dns_lookup_ms),
            "tcp_connect_ms": _round_ms(self.tcp_connect_ms),
            "tls_handshake_ms": _round_ms(self.tls_handshake_ms),
            "server_wait_ms": _round_ms(self.server_wait_ms),
            "http_ttfb_ms": _round_ms(self.http_ttfb_ms),
            "prefill_wait_ms": _round_ms(self.prefill_wait_ms),
            "ttft_ms": _round_ms(self.ttft_ms),
            "first_content_token_ms": (
                _round_ms(self.first_content_token_ms)
                if self.first_content_token_ms is not None
                else None
            ),
            "thinking_duration_ms": _round_ms(self.thinking_duration_ms),
            "content_duration_ms": _round_ms(self.content_duration_ms),
            "total_wall_ms": _round_ms(self.total_wall_ms),
        }


@dataclass(frozen=True)
class LatencyPercentiles:
    """Summary percentiles and dispersion metrics in milliseconds."""

    count: int
    min_ms: float
    p50_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    mean_ms: float
    stdev_ms: float

    @classmethod
    def from_samples(cls, samples: Sequence[float]) -> LatencyPercentiles:
        if not samples:
            return cls(
                count=0,
                min_ms=0.0,
                p50_ms=0.0,
                p90_ms=0.0,
                p95_ms=0.0,
                p99_ms=0.0,
                max_ms=0.0,
                mean_ms=0.0,
                stdev_ms=0.0,
            )
        ordered = sorted(float(x) for x in samples)
        mean_val = statistics.fmean(ordered)
        stdev_val = statistics.stdev(ordered) if len(ordered) >= 2 else 0.0
        return cls(
            count=len(ordered),
            min_ms=ordered[0],
            p50_ms=_percentile(ordered, 50.0),
            p90_ms=_percentile(ordered, 90.0),
            p95_ms=_percentile(ordered, 95.0),
            p99_ms=_percentile(ordered, 99.0),
            max_ms=ordered[-1],
            mean_ms=mean_val,
            stdev_ms=stdev_val,
        )

    def to_dict(self) -> dict[str, int | float]:
        return {
            "count": self.count,
            "min_ms": _round_ms(self.min_ms),
            "p50_ms": _round_ms(self.p50_ms),
            "p90_ms": _round_ms(self.p90_ms),
            "p95_ms": _round_ms(self.p95_ms),
            "p99_ms": _round_ms(self.p99_ms),
            "max_ms": _round_ms(self.max_ms),
            "mean_ms": _round_ms(self.mean_ms),
            "stdev_ms": _round_ms(self.stdev_ms),
        }


@dataclass(frozen=True)
class RunMetrics:
    """Complete telemetry for a single streaming HTTP request."""

    run_index: int
    status_code: int
    provider: str
    model: str
    endpoint_display: str
    is_tls: bool
    phases: PhaseTimings
    itl: LatencyPercentiles
    itl_samples_ms: tuple[float, ...]
    chunk_count: int
    reasoning_tokens: int
    content_tokens: int
    estimated_tokens: int
    total_bytes: int
    tokens_per_sec: float
    decode_tokens_per_sec: float
    stall_threshold_ms: float
    stall_count: int
    max_stall_ms: float
    has_reasoning: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_index": self.run_index,
            "status_code": self.status_code,
            "provider": self.provider,
            "model": self.model,
            "endpoint": self.endpoint_display,
            "is_tls": self.is_tls,
            "phases": self.phases.to_dict(),
            "itl": self.itl.to_dict(),
            "chunk_count": self.chunk_count,
            "reasoning_tokens": self.reasoning_tokens,
            "content_tokens": self.content_tokens,
            "estimated_tokens": self.estimated_tokens,
            "total_bytes": self.total_bytes,
            "tokens_per_sec": round(self.tokens_per_sec, 2),
            "decode_tokens_per_sec": round(self.decode_tokens_per_sec, 2),
            "stall_threshold_ms": round(self.stall_threshold_ms, 1),
            "stall_count": self.stall_count,
            "max_stall_ms": _round_ms(self.max_stall_ms),
            "has_reasoning": self.has_reasoning,
        }


@dataclass(frozen=True)
class BenchmarkSummary:
    """Aggregated multi-run statistics for a single streaming endpoint."""

    label: str
    endpoint_display: str
    provider: str
    model: str
    is_tls: bool
    runs: tuple[RunMetrics, ...]
    ttft_stats: LatencyPercentiles
    total_wall_stats: LatencyPercentiles
    itl_stats: LatencyPercentiles
    median_phases: PhaseTimings
    mean_tokens_per_sec: float
    median_tokens_per_sec: float
    mean_decode_tokens_per_sec: float
    mean_estimated_tokens: float
    mean_reasoning_tokens: float
    mean_content_tokens: float
    mean_chunks: float
    total_stalls: int
    max_stall_ms: float
    stall_threshold_ms: float
    has_reasoning: bool
    pooled_itl_samples_ms: tuple[float, ...]

    @classmethod
    def from_runs(
        cls,
        runs: Sequence[RunMetrics],
        label: str | None = None,
    ) -> BenchmarkSummary:
        if not runs:
            raise ValueError("BenchmarkSummary.from_runs requires at least one RunMetrics entry.")

        run_tuple = tuple(runs)
        first = run_tuple[0]
        resolved_label = label or (first.model if first.model != "unknown" else first.endpoint_display)

        ttft_samples = [r.phases.ttft_ms for r in run_tuple]
        wall_samples = [r.phases.total_wall_ms for r in run_tuple]
        pooled_itl: list[float] = []
        for r in run_tuple:
            pooled_itl.extend(r.itl_samples_ms)

        # Pick the run with the median TTFT as representative phase breakdown, or median per phase
        first_content_vals = [
            r.phases.first_content_token_ms
            for r in run_tuple
            if r.phases.first_content_token_ms is not None
        ]
        median_phases = PhaseTimings(
            dns_lookup_ms=statistics.median(r.phases.dns_lookup_ms for r in run_tuple),
            tcp_connect_ms=statistics.median(r.phases.tcp_connect_ms for r in run_tuple),
            tls_handshake_ms=statistics.median(r.phases.tls_handshake_ms for r in run_tuple),
            server_wait_ms=statistics.median(r.phases.server_wait_ms for r in run_tuple),
            http_ttfb_ms=statistics.median(r.phases.http_ttfb_ms for r in run_tuple),
            prefill_wait_ms=statistics.median(r.phases.prefill_wait_ms for r in run_tuple),
            ttft_ms=statistics.median(ttft_samples),
            first_content_token_ms=(
                statistics.median(first_content_vals) if first_content_vals else None
            ),
            thinking_duration_ms=statistics.median(
                r.phases.thinking_duration_ms for r in run_tuple
            ),
            content_duration_ms=statistics.median(r.phases.content_duration_ms for r in run_tuple),
            total_wall_ms=statistics.median(wall_samples),
        )

        tps_vals = [r.tokens_per_sec for r in run_tuple]
        decode_tps_vals = [r.decode_tokens_per_sec for r in run_tuple]
        resolved_model = next((r.model for r in run_tuple if r.model != "unknown"), first.model)

        return cls(
            label=resolved_label,
            endpoint_display=first.endpoint_display,
            provider=first.provider,
            model=resolved_model,
            is_tls=first.is_tls,
            runs=run_tuple,
            ttft_stats=LatencyPercentiles.from_samples(ttft_samples),
            total_wall_stats=LatencyPercentiles.from_samples(wall_samples),
            itl_stats=LatencyPercentiles.from_samples(pooled_itl),
            median_phases=median_phases,
            mean_tokens_per_sec=statistics.fmean(tps_vals),
            median_tokens_per_sec=statistics.median(tps_vals),
            mean_decode_tokens_per_sec=statistics.fmean(decode_tps_vals),
            mean_estimated_tokens=statistics.fmean(r.estimated_tokens for r in run_tuple),
            mean_reasoning_tokens=statistics.fmean(r.reasoning_tokens for r in run_tuple),
            mean_content_tokens=statistics.fmean(r.content_tokens for r in run_tuple),
            mean_chunks=statistics.fmean(r.chunk_count for r in run_tuple),
            total_stalls=sum(r.stall_count for r in run_tuple),
            max_stall_ms=max((r.max_stall_ms for r in run_tuple), default=0.0),
            stall_threshold_ms=first.stall_threshold_ms,
            has_reasoning=any(r.has_reasoning for r in run_tuple),
            pooled_itl_samples_ms=tuple(pooled_itl),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "endpoint": self.endpoint_display,
            "provider": self.provider,
            "model": self.model,
            "is_tls": self.is_tls,
            "run_count": len(self.runs),
            "ttft": self.ttft_stats.to_dict(),
            "total_wall": self.total_wall_stats.to_dict(),
            "itl": self.itl_stats.to_dict(),
            "median_phases": self.median_phases.to_dict(),
            "mean_tokens_per_sec": round(self.mean_tokens_per_sec, 2),
            "median_tokens_per_sec": round(self.median_tokens_per_sec, 2),
            "mean_decode_tokens_per_sec": round(self.mean_decode_tokens_per_sec, 2),
            "mean_estimated_tokens": round(self.mean_estimated_tokens, 1),
            "mean_reasoning_tokens": round(self.mean_reasoning_tokens, 1),
            "mean_content_tokens": round(self.mean_content_tokens, 1),
            "mean_chunks": round(self.mean_chunks, 1),
            "total_stalls": self.total_stalls,
            "max_stall_ms": _round_ms(self.max_stall_ms),
            "stall_threshold_ms": round(self.stall_threshold_ms, 1),
            "has_reasoning": self.has_reasoning,
            "runs": [r.to_dict() for r in self.runs],
        }


@dataclass(frozen=True)
class ComparisonResult:
    """Head-to-head comparison between two streaming endpoints or model profiles."""

    target_a: BenchmarkSummary
    target_b: BenchmarkSummary
    ttft_winner: str
    ttft_factor: float
    itl_p50_winner: str
    itl_p50_factor: float
    itl_p95_winner: str
    itl_p95_factor: float
    throughput_winner: str
    throughput_factor: float
    wall_winner: str
    wall_factor: float
    headline: str

    @classmethod
    def from_summaries(
        cls,
        target_a: BenchmarkSummary,
        target_b: BenchmarkSummary,
    ) -> ComparisonResult:
        def _faster_latency(val_a: float, val_b: float) -> tuple[str, float]:
            eps = 1e-6
            safe_a = max(val_a, eps)
            safe_b = max(val_b, eps)
            if safe_a <= safe_b:
                return (target_a.label, safe_b / safe_a)
            return (target_b.label, safe_a / safe_b)

        def _higher_rate(rate_a: float, rate_b: float) -> tuple[str, float]:
            eps = 1e-6
            safe_a = max(rate_a, eps)
            safe_b = max(rate_b, eps)
            if safe_a >= safe_b:
                return (target_a.label, safe_a / safe_b)
            return (target_b.label, safe_b / safe_a)

        ttft_winner, ttft_factor = _faster_latency(
            target_a.ttft_stats.p50_ms,
            target_b.ttft_stats.p50_ms,
        )
        itl50_winner, itl50_factor = _faster_latency(
            target_a.itl_stats.p50_ms,
            target_b.itl_stats.p50_ms,
        )
        itl95_winner, itl95_factor = _faster_latency(
            target_a.itl_stats.p95_ms,
            target_b.itl_stats.p95_ms,
        )
        tps_winner, tps_factor = _higher_rate(
            target_a.median_tokens_per_sec,
            target_b.median_tokens_per_sec,
        )
        wall_winner, wall_factor = _faster_latency(
            target_a.total_wall_stats.p50_ms,
            target_b.total_wall_stats.p50_ms,
        )

        other_for_ttft = target_b.label if ttft_winner == target_a.label else target_a.label
        if ttft_winner == tps_winner:
            headline = (
                f"`{ttft_winner}` achieved {ttft_factor:.2f}x lower median TTFT "
                f"and {tps_factor:.2f}x higher tok/s than `{other_for_ttft}`"
            )
        else:
            headline = (
                f"`{ttft_winner}` achieved {ttft_factor:.2f}x lower median TTFT, "
                f"while `{tps_winner}` delivered {tps_factor:.2f}x higher tok/s"
            )

        return cls(
            target_a=target_a,
            target_b=target_b,
            ttft_winner=ttft_winner,
            ttft_factor=ttft_factor,
            itl_p50_winner=itl50_winner,
            itl_p50_factor=itl50_factor,
            itl_p95_winner=itl95_winner,
            itl_p95_factor=itl95_factor,
            throughput_winner=tps_winner,
            throughput_factor=tps_factor,
            wall_winner=wall_winner,
            wall_factor=wall_factor,
            headline=headline,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "headline": self.headline,
            "comparison": {
                "ttft_winner": self.ttft_winner,
                "ttft_speedup_factor": round(self.ttft_factor, 3),
                "itl_p50_winner": self.itl_p50_winner,
                "itl_p50_speedup_factor": round(self.itl_p50_factor, 3),
                "itl_p95_winner": self.itl_p95_winner,
                "itl_p95_speedup_factor": round(self.itl_p95_factor, 3),
                "throughput_winner": self.throughput_winner,
                "throughput_ratio": round(self.throughput_factor, 3),
                "wall_winner": self.wall_winner,
                "wall_speedup_factor": round(self.wall_factor, 3),
            },
            "target_a": self.target_a.to_dict(),
            "target_b": self.target_b.to_dict(),
        }
