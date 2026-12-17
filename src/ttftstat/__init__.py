"""ttftstat — httpstat meets hyperfine for LLM & SSE streaming APIs."""

from __future__ import annotations

from ttftstat.mock_server import BUILTIN_PROFILES, EphemeralSSEServer, SimulationProfile
from ttftstat.models import (
    BenchmarkSummary,
    ComparisonResult,
    LatencyPercentiles,
    PhaseTimings,
    ProviderName,
    RunMetrics,
    StreamChunkEvent,
)
from ttftstat.probe import (
    ProbeConfig,
    ProbeError,
    ProbeHTTPError,
    probe_once,
    redact_headers,
    run_benchmark,
    sanitize_url,
)
from ttftstat.reporters import (
    render_comparison_json,
    render_comparison_markdown,
    render_comparison_svg,
    render_comparison_terminal,
    render_summary_json,
    render_summary_markdown,
    render_summary_svg,
    render_summary_terminal,
)
from ttftstat.sse_parsers import StreamingChunkParser, estimate_chunk_tokens

__version__ = "0.1.0"

__all__ = [
    "BUILTIN_PROFILES",
    "BenchmarkSummary",
    "ComparisonResult",
    "EphemeralSSEServer",
    "LatencyPercentiles",
    "PhaseTimings",
    "ProbeConfig",
    "ProbeError",
    "ProbeHTTPError",
    "ProviderName",
    "RunMetrics",
    "SimulationProfile",
    "StreamChunkEvent",
    "StreamingChunkParser",
    "__version__",
    "estimate_chunk_tokens",
    "probe_once",
    "redact_headers",
    "render_comparison_json",
    "render_comparison_markdown",
    "render_comparison_svg",
    "render_comparison_terminal",
    "render_summary_json",
    "render_summary_markdown",
    "render_summary_svg",
    "render_summary_terminal",
    "run_benchmark",
    "sanitize_url",
]
