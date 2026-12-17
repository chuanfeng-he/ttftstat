"""Terminal waterfall, hyperfine-style comparison, Markdown, JSON, and SVG reporters."""

from __future__ import annotations

import html
import json
import math
import os
from collections.abc import Sequence

from ttftstat.models import BenchmarkSummary, ComparisonResult


def should_use_color(force_no_color: bool = False) -> bool:
    """Respect --no-color, https://no-color.org/ NO_COLOR env var, and TERM=dumb."""
    if force_no_color:
        return False
    if os.environ.get("NO_COLOR") is not None:
        return False
    return os.environ.get("TERM", "").lower() != "dumb"


class _Palette:
    """ANSI styling helper that degrades cleanly to plain text when NO_COLOR is active."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def _wrap(self, code: str, text: str) -> str:
        if not self.enabled:
            return text
        return f"\033[{code}m{text}\033[0m"

    def bold(self, text: str) -> str:
        return self._wrap("1", text)

    def dim(self, text: str) -> str:
        return self._wrap("2", text)

    def cyan(self, text: str) -> str:
        return self._wrap("36", text)

    def bold_cyan(self, text: str) -> str:
        return self._wrap("1;36", text)

    def green(self, text: str) -> str:
        return self._wrap("32", text)

    def bold_green(self, text: str) -> str:
        return self._wrap("1;32", text)

    def yellow(self, text: str) -> str:
        return self._wrap("33", text)

    def bold_yellow(self, text: str) -> str:
        return self._wrap("1;33", text)

    def magenta(self, text: str) -> str:
        return self._wrap("35", text)

    def bold_magenta(self, text: str) -> str:
        return self._wrap("1;35", text)

    def red(self, text: str) -> str:
        return self._wrap("31", text)

    def bold_red(self, text: str) -> str:
        return self._wrap("1;31", text)

    def blue(self, text: str) -> str:
        return self._wrap("34", text)


def _fmt_ms(val: float) -> str:
    if val >= 1000.0:
        return f"{val:,.1f} ms"
    if val >= 100.0:
        return f"{val:.1f} ms"
    return f"{val:.2f} ms"


def _timeline_bar(
    start_ms: float,
    duration_ms: float,
    total_ms: float,
    width: int = 34,
    fill_char: str = "█",
) -> tuple[str, str, str]:
    """Build (leading_spaces, active_bar, trailing_spaces) across fixed timeline width."""
    if total_ms <= 0.0 or duration_ms <= 0.0:
        return ("", "·", " " * (width - 1))

    clamped_start = max(0.0, min(start_ms, total_ms))
    clamped_end = max(clamped_start, min(start_ms + duration_ms, total_ms))

    start_col = int(math.floor((clamped_start / total_ms) * width))
    end_col = int(math.ceil((clamped_end / total_ms) * width))
    if start_col >= width:
        start_col = width - 1
    if end_col <= start_col:
        end_col = min(width, start_col + 1)

    bar_len = max(1, end_col - start_col)
    trail_len = max(0, width - start_col - bar_len)
    return (" " * start_col, fill_char * bar_len, " " * trail_len)


def _build_histogram_lines(
    samples: Sequence[float],
    pal: _Palette,
    bins: int = 6,
    bar_width: int = 24,
) -> list[str]:
    """Render an adaptive horizontal Unicode histogram of Inter-Token Latency samples."""
    if not samples:
        return [f"  {pal.dim('(single-chunk response — no inter-token intervals recorded)')}"]

    ordered = sorted(samples)
    lo = ordered[0]
    hi = ordered[-1]
    total = len(ordered)

    if hi - lo < 1e-6:
        full_bar = pal.cyan("▇" * bar_width)
        return [f"  {lo:7.2f} – {hi:7.2f} ms │{full_bar}│ {total:4d} (100.0%)"]

    actual_bins = min(bins, max(3, total))
    step = (hi - lo) / actual_bins
    counts = [0] * actual_bins
    for val in ordered:
        idx = int((val - lo) / step)
        if idx >= actual_bins:
            idx = actual_bins - 1
        counts[idx] += 1

    peak = max(counts) or 1
    lines: list[str] = []
    for idx, cnt in enumerate(counts):
        b_start = lo + idx * step
        b_end = lo + (idx + 1) * step
        filled = int(round((cnt / peak) * bar_width)) if cnt > 0 else 0
        if cnt > 0 and filled == 0:
            filled = 1
        pad = bar_width - filled
        pct = (cnt / total) * 100.0
        # Color tail latency bins in yellow/magenta so jitter spikes stand out
        if idx >= actual_bins - 1 and b_end > ordered[int(0.9 * (total - 1))] * 1.35:
            colored_bar = pal.yellow("▇" * filled)
        else:
            colored_bar = pal.cyan("▇" * filled)
        lines.append(
            f"  {b_start:7.2f} – {b_end:7.2f} ms │{colored_bar}{' ' * pad}│ {cnt:4d} ({pct:5.1f}%)"
        )
    return lines


def render_summary_terminal(summary: BenchmarkSummary, no_color: bool = False) -> str:
    """Render an httpstat-inspired phase waterfall, ITL histogram, and throughput card."""
    pal = _Palette(should_use_color(force_no_color=no_color))
    ph = summary.median_phases
    run_count = len(summary.runs)
    status_code = summary.runs[0].status_code

    lines: list[str] = []
    lines.append(
        pal.bold_cyan("╭──────────────────────────────────────────────────────────────────────────────╮")
    )
    lines.append(
        f"{pal.bold_cyan('│')} {pal.bold('ttftstat')} · LLM & SSE Streaming Waterfall, TTFT & Tail-Jitter Profiler        {pal.bold_cyan('│')}"
    )
    lines.append(
        pal.bold_cyan("╰──────────────────────────────────────────────────────────────────────────────╯")
    )
    lines.append(f"  {pal.dim('Target   :')} {pal.bold(summary.label)} ({summary.endpoint_display})")
    lines.append(
        f"  {pal.dim('Protocol :')} {pal.cyan(summary.provider)}  ·  "
        f"{pal.dim('Model:')} {pal.bold(summary.model)}  ·  "
        f"{pal.dim('Status:')} {pal.green(f'HTTP {status_code}')}  ·  "
        f"{pal.dim('Runs:')} {run_count}"
    )
    lines.append("")

    # httpstat-style top callout strip
    dns_s = _fmt_ms(ph.dns_lookup_ms).center(10)
    tcp_s = _fmt_ms(ph.tcp_connect_ms).center(10)
    tls_s = (_fmt_ms(ph.tls_handshake_ms) if summary.is_tls else "0.00 ms").center(10)
    ttfb_s = _fmt_ms(ph.http_ttfb_ms).center(12)
    ttft_s = _fmt_ms(ph.ttft_ms).center(14)
    wall_s = _fmt_ms(ph.total_wall_ms).center(14)

    hdr_label = "median across runs" if run_count > 1 else "single stream probe"
    lines.append(f"  {pal.bold('Socket-to-Token Milestones')} {pal.dim(f'({hdr_label})')}")
    lines.append("  ┌──────────┬──────────┬──────────┬────────────┬──────────────┬──────────────┐")
    lines.append(
        f"  │   {pal.cyan('DNS')}    │   {pal.cyan('TCP')}    │   {pal.cyan('TLS')}    │ "
        f"{pal.blue('HTTP TTFB')}  │ {pal.bold_green('TTFT (1st)')}   │  {pal.bold('Total Wall')}  │"
    )
    lines.append(
        f"  │{dns_s}│{tcp_s}│{tls_s}│{ttfb_s}│{pal.bold_green(ttft_s)}│{wall_s}│"
    )
    lines.append("  └──────────┴──────────┴──────────┴────────────┴──────────────┴──────────────┘")
    lines.append("")

    # Chronological Phase Waterfall
    lines.append(f"  {pal.bold('Phase Waterfall Timeline')}")
    total = max(ph.total_wall_ms, 0.001)
    bar_w = 34

    t_cursor = 0.0
    waterfall_specs: list[tuple[str, float, float, str, str]] = [
        ("DNS Lookup", 0.0, ph.dns_lookup_ms, "cyan", ""),
    ]
    t_cursor += ph.dns_lookup_ms
    waterfall_specs.append(("TCP Connect", t_cursor, ph.tcp_connect_ms, "cyan", ""))
    t_cursor += ph.tcp_connect_ms
    tls_note = "" if summary.is_tls else "(http)"
    waterfall_specs.append(("TLS Handshake", t_cursor, ph.tls_handshake_ms, "cyan", tls_note))
    t_cursor += ph.tls_handshake_ms
    waterfall_specs.append(
        ("HTTP Headers", t_cursor, ph.server_wait_ms, "blue", f"TTFB {_fmt_ms(ph.http_ttfb_ms)}")
    )
    waterfall_specs.append(
        (
            "Prefill -> TTFT",
            ph.http_ttfb_ms,
            ph.prefill_wait_ms,
            "green",
            f"TTFT {_fmt_ms(ph.ttft_ms)}",
        )
    )

    if summary.has_reasoning:
        first_ans_note = (
            f"1st answer @ {_fmt_ms(ph.first_content_token_ms)}"
            if ph.first_content_token_ms is not None
            else "reasoning only"
        )
        waterfall_specs.append(
            (
                "Reasoning / Think",
                ph.ttft_ms,
                ph.thinking_duration_ms,
                "magenta",
                first_ans_note,
            )
        )
        content_start = ph.ttft_ms + ph.thinking_duration_ms
    else:
        waterfall_specs.append(("Reasoning / Think", ph.ttft_ms, 0.0, "dim", "(no reasoning deltas)"))
        content_start = ph.ttft_ms

    waterfall_specs.append(
        ("Content Streaming", content_start, ph.content_duration_ms, "cyan", "")
    )

    for title, start_ms, dur_ms, color_key, note in waterfall_specs:
        lead, bar, trail = _timeline_bar(start_ms, dur_ms, total, width=bar_w)
        if color_key == "green":
            styled_bar = pal.bold_green(bar)
        elif color_key == "magenta":
            styled_bar = pal.bold_magenta(bar)
        elif color_key == "blue":
            styled_bar = pal.blue(bar)
        elif color_key == "dim":
            styled_bar = pal.dim(bar)
        else:
            styled_bar = pal.cyan(bar)

        suffix = f"  {pal.dim(note)}" if note else ""
        lines.append(
            f"  {title:<18} │{lead}{styled_bar}{trail}│ {_fmt_ms(dur_ms):>10}{suffix}"
        )

    full_bar = pal.bold("━" * bar_w)
    lines.append(f"  {'Total Wall Time':<18} │{full_bar}│ {pal.bold(_fmt_ms(ph.total_wall_ms)):>10}")
    lines.append("")

    # Inter-Token Latency (ITL) Percentiles & Histogram
    itl = summary.itl_stats
    lines.append(f"  {pal.bold('Inter-Token Latency (ITL) & Tail Jitter')}")
    lines.append(
        f"    {pal.dim('p50:')} {pal.bold_green(_fmt_ms(itl.p50_ms))}  ·  "
        f"{pal.dim('p90:')} {_fmt_ms(itl.p90_ms)}  ·  "
        f"{pal.dim('p95:')} {pal.yellow(_fmt_ms(itl.p95_ms))}  ·  "
        f"{pal.dim('p99:')} {pal.bold_yellow(_fmt_ms(itl.p99_ms))}  ·  "
        f"{pal.dim('max:')} {_fmt_ms(itl.max_ms)}"
    )
    stall_badge = (
        pal.green("0 stalls")
        if summary.total_stalls == 0
        else pal.bold_red(
            f"{summary.total_stalls} stall(s) > {summary.stall_threshold_ms:.0f}ms "
            f"(peak {_fmt_ms(summary.max_stall_ms)})"
        )
    )
    lines.append(
        f"    {pal.dim('mean ± σ:')} {itl.mean_ms:.2f} ± {itl.stdev_ms:.2f} ms  ·  "
        f"{pal.dim('samples:')} {itl.count}  ·  "
        f"{pal.dim('stalls:')} {stall_badge}"
    )
    lines.extend(_build_histogram_lines(summary.pooled_itl_samples_ms, pal))
    lines.append("")

    # Throughput & Multi-Run Card
    lines.append(f"  {pal.bold('Throughput & Token Summary')}")
    lines.append(
        f"    {pal.dim('Throughput :')} {pal.bold_cyan(f'{summary.median_tokens_per_sec:.1f} tok/s')} overall  ·  "
        f"{pal.cyan(f'{summary.mean_decode_tokens_per_sec:.1f} tok/s')} decode (post-TTFT)"
    )
    tok_breakdown = (
        f"{summary.mean_reasoning_tokens:.1f} reasoning + {summary.mean_content_tokens:.1f} content"
        if summary.has_reasoning
        else f"{summary.mean_content_tokens:.1f} content"
    )
    lines.append(
        f"    {pal.dim('Tokens     :')} {summary.mean_estimated_tokens:.1f} est. tokens/run "
        f"({tok_breakdown}) across {summary.mean_chunks:.1f} SSE chunks"
    )
    if run_count > 1:
        ts = summary.ttft_stats
        lines.append(
            f"    {pal.dim('TTFT Stats :')} median {pal.bold(_fmt_ms(ts.p50_ms))}  "
            f"(mean {ts.mean_ms:.2f} ± {ts.stdev_ms:.2f} ms, min {_fmt_ms(ts.min_ms)} … max {_fmt_ms(ts.max_ms)})"
        )

    return "\n".join(lines)


def render_comparison_terminal(comp: ComparisonResult, no_color: bool = False) -> str:
    """Render a hyperfine-inspired side-by-side streaming benchmark comparison."""
    pal = _Palette(should_use_color(force_no_color=no_color))
    a = comp.target_a
    b = comp.target_b

    lines: list[str] = []
    lines.append(
        pal.bold_cyan("╭──────────────────────────────────────────────────────────────────────────────╮")
    )
    lines.append(
        f"{pal.bold_cyan('│')} {pal.bold('ttftstat compare')} · Head-to-Head Streaming Latency & Throughput Benchmark     {pal.bold_cyan('│')}"
    )
    lines.append(
        pal.bold_cyan("╰──────────────────────────────────────────────────────────────────────────────╯")
    )

    for idx, target in enumerate((a, b), start=1):
        ts = target.ttft_stats
        itl = target.itl_stats
        think_txt = (
            f" · thinking {_fmt_ms(target.median_phases.thinking_duration_ms)}"
            if target.has_reasoning
            else ""
        )
        lines.append(
            f"  {pal.bold(f'Benchmark {idx}:')} {pal.bold_cyan(target.label)} "
            f"{pal.dim(f'({target.model} · {len(target.runs)} runs)')}"
        )
        lines.append(
            f"    TTFT (median ± σ): {pal.bold_green(_fmt_ms(ts.p50_ms))} ± {ts.stdev_ms:.2f} ms   "
            f"[min {_fmt_ms(ts.min_ms)} … max {_fmt_ms(ts.max_ms)}]{think_txt}"
        )
        lines.append(
            f"    ITL  (p50 / p95 / p99): {_fmt_ms(itl.p50_ms)} / {_fmt_ms(itl.p95_ms)} / {_fmt_ms(itl.p99_ms)}   ·   "
            f"Throughput: {pal.bold(f'{target.median_tokens_per_sec:.1f} tok/s')} "
            f"(decode {target.mean_decode_tokens_per_sec:.1f} tok/s)"
        )
        lines.append("")

    col_a = a.label[:20]
    col_b = b.label[:20]
    lines.append(
        f"  {'Metric':<22} │ {col_a:>20} │ {col_b:>20} │ {'Relative Winner':<24}"
    )
    lines.append(f"  {'─' * 22}─┼─{'─' * 20}─┼─{'─' * 20}─┼─{'─' * 24}")

    rows: list[tuple[str, str, str, str]] = [
        (
            "TTFT (p50 median)",
            _fmt_ms(a.ttft_stats.p50_ms),
            _fmt_ms(b.ttft_stats.p50_ms),
            pal.bold_green(f"{comp.ttft_winner} ({comp.ttft_factor:.2f}x lower)"),
        ),
        (
            "TTFT (p95 tail)",
            _fmt_ms(a.ttft_stats.p95_ms),
            _fmt_ms(b.ttft_stats.p95_ms),
            _winner_badge_low(a.label, a.ttft_stats.p95_ms, b.label, b.ttft_stats.p95_ms, pal),
        ),
        (
            "ITL (p50 median)",
            _fmt_ms(a.itl_stats.p50_ms),
            _fmt_ms(b.itl_stats.p50_ms),
            pal.green(f"{comp.itl_p50_winner} ({comp.itl_p50_factor:.2f}x lower)"),
        ),
        (
            "ITL (p95 jitter)",
            _fmt_ms(a.itl_stats.p95_ms),
            _fmt_ms(b.itl_stats.p95_ms),
            pal.green(f"{comp.itl_p95_winner} ({comp.itl_p95_factor:.2f}x lower)"),
        ),
        (
            "ITL (p99 tail)",
            _fmt_ms(a.itl_stats.p99_ms),
            _fmt_ms(b.itl_stats.p99_ms),
            _winner_badge_low(a.label, a.itl_stats.p99_ms, b.label, b.itl_stats.p99_ms, pal),
        ),
        (
            "Reasoning Phase",
            _fmt_ms(a.median_phases.thinking_duration_ms),
            _fmt_ms(b.median_phases.thinking_duration_ms),
            pal.dim("thinking overhead"),
        ),
        (
            "Throughput (tok/s)",
            f"{a.median_tokens_per_sec:.1f} tok/s",
            f"{b.median_tokens_per_sec:.1f} tok/s",
            pal.bold_cyan(f"{comp.throughput_winner} ({comp.throughput_factor:.2f}x higher)"),
        ),
        (
            "Decode Speed (tok/s)",
            f"{a.mean_decode_tokens_per_sec:.1f} tok/s",
            f"{b.mean_decode_tokens_per_sec:.1f} tok/s",
            _winner_badge_high(
                a.label,
                a.mean_decode_tokens_per_sec,
                b.label,
                b.mean_decode_tokens_per_sec,
                pal,
            ),
        ),
        (
            "Total Wall (p50)",
            _fmt_ms(a.total_wall_stats.p50_ms),
            _fmt_ms(b.total_wall_stats.p50_ms),
            pal.green(f"{comp.wall_winner} ({comp.wall_factor:.2f}x faster)"),
        ),
        (
            f"Stalls (>{a.stall_threshold_ms:.0f}ms)",
            str(a.total_stalls),
            str(b.total_stalls),
            pal.green("0 stalls") if (a.total_stalls + b.total_stalls) == 0 else pal.yellow("check stalls"),
        ),
    ]

    for metric, val_a, val_b, win_txt in rows:
        lines.append(f"  {metric:<22} │ {val_a:>20} │ {val_b:>20} │ {win_txt}")

    lines.append("")
    lines.append(f"  {pal.bold('Summary')}")
    clean_headline = comp.headline.replace("`", "'")
    lines.append(f"    {pal.bold_green('✦')} {pal.bold(clean_headline)}")
    return "\n".join(lines)


def _winner_badge_low(
    label_a: str,
    val_a: float,
    label_b: str,
    val_b: float,
    pal: _Palette,
) -> str:
    eps = 1e-6
    sa = max(val_a, eps)
    sb = max(val_b, eps)
    if sa <= sb:
        return pal.green(f"{label_a} ({sb / sa:.2f}x lower)")
    return pal.green(f"{label_b} ({sa / sb:.2f}x lower)")


def _winner_badge_high(
    label_a: str,
    val_a: float,
    label_b: str,
    val_b: float,
    pal: _Palette,
) -> str:
    eps = 1e-6
    sa = max(val_a, eps)
    sb = max(val_b, eps)
    if sa >= sb:
        return pal.cyan(f"{label_a} ({sa / sb:.2f}x higher)")
    return pal.cyan(f"{label_b} ({sb / sa:.2f}x higher)")


def render_summary_markdown(summary: BenchmarkSummary) -> str:
    """Render GitHub-Flavored Markdown benchmark summary table."""
    ph = summary.median_phases
    itl = summary.itl_stats
    ts = summary.ttft_stats

    lines = [
        f"### `ttftstat` Streaming Benchmark — `{summary.label}`",
        "",
        f"- **Endpoint**: `{summary.endpoint_display}` (`{summary.provider}`, model `{summary.model}`, {len(summary.runs)} run(s))",
        f"- **Median TTFT**: **{ts.p50_ms:.2f} ms** (p95: {ts.p95_ms:.2f} ms) · **Throughput**: **{summary.median_tokens_per_sec:.1f} tok/s** (decode: {summary.mean_decode_tokens_per_sec:.1f} tok/s)",
        "",
        "| Lifecycle Phase / Metric | Value | Notes |",
        "| :--- | ---: | :--- |",
        f"| DNS Lookup | `{ph.dns_lookup_ms:.2f} ms` | `socket.getaddrinfo` |",
        f"| TCP Connect | `{ph.tcp_connect_ms:.2f} ms` | `SOCK_STREAM` handshake |",
        f"| TLS Handshake | `{ph.tls_handshake_ms:.2f} ms` | `{'TLS active' if summary.is_tls else 'plaintext HTTP'}` |",
        f"| HTTP Headers (TTFB) | `{ph.http_ttfb_ms:.2f} ms` | Server wait `{ph.server_wait_ms:.2f} ms` |",
        f"| **TTFT (First Token)** | **`{ph.ttft_ms:.2f} ms`** | Prefill after headers `{ph.prefill_wait_ms:.2f} ms` |",
        f"| Reasoning / Thinking | `{ph.thinking_duration_ms:.2f} ms` | `{summary.mean_reasoning_tokens:.1f}` est. reasoning tokens |",
        f"| Content Generation | `{ph.content_duration_ms:.2f} ms` | `{summary.mean_content_tokens:.1f}` est. content tokens |",
        f"| **ITL (p50 / p95 / p99)** | **`{itl.p50_ms:.2f}` / `{itl.p95_ms:.2f}` / `{itl.p99_ms:.2f} ms`** | `{itl.count}` token intervals (`±{itl.stdev_ms:.2f} ms`) |",
        f"| Stalls (`>{summary.stall_threshold_ms:.0f} ms`) | `{summary.total_stalls}` | Peak interval `{summary.max_stall_ms:.2f} ms` |",
        f"| **Total Wall Time** | **`{ph.total_wall_ms:.2f} ms`** | **`{summary.median_tokens_per_sec:.1f} tok/s`** |",
    ]
    return "\n".join(lines)


def render_comparison_markdown(comp: ComparisonResult) -> str:
    """Render GitHub-Flavored Markdown side-by-side comparison table."""
    a = comp.target_a
    b = comp.target_b
    lines = [
        "### `ttftstat` Head-to-Head Streaming Benchmark",
        "",
        f"> **Summary:** {comp.headline}",
        "",
        f"| Metric | `{a.label}` (`{a.model}`) | `{b.label}` (`{b.model}`) | Winner |",
        "| :--- | ---: | ---: | :--- |",
        f"| **TTFT (p50)** | `{a.ttft_stats.p50_ms:.2f} ms` | `{b.ttft_stats.p50_ms:.2f} ms` | **`{comp.ttft_winner}` ({comp.ttft_factor:.2f}x lower)** |",
        f"| TTFT (p95) | `{a.ttft_stats.p95_ms:.2f} ms` | `{b.ttft_stats.p95_ms:.2f} ms` | `{comp.ttft_winner}` |",
        f"| **ITL (p50)** | `{a.itl_stats.p50_ms:.2f} ms` | `{b.itl_stats.p50_ms:.2f} ms` | **`{comp.itl_p50_winner}` ({comp.itl_p50_factor:.2f}x lower)** |",
        f"| **ITL (p95)** | `{a.itl_stats.p95_ms:.2f} ms` | `{b.itl_stats.p95_ms:.2f} ms` | **`{comp.itl_p95_winner}` ({comp.itl_p95_factor:.2f}x lower)** |",
        f"| ITL (p99) | `{a.itl_stats.p99_ms:.2f} ms` | `{b.itl_stats.p99_ms:.2f} ms` | `{a.label if a.itl_stats.p99_ms <= b.itl_stats.p99_ms else b.label}` |",
        f"| Reasoning Duration | `{a.median_phases.thinking_duration_ms:.2f} ms` | `{b.median_phases.thinking_duration_ms:.2f} ms` | — |",
        f"| **Throughput (tok/s)** | `{a.median_tokens_per_sec:.1f} tok/s` | `{b.median_tokens_per_sec:.1f} tok/s` | **`{comp.throughput_winner}` ({comp.throughput_factor:.2f}x higher)** |",
        f"| Decode Speed (tok/s) | `{a.mean_decode_tokens_per_sec:.1f} tok/s` | `{b.mean_decode_tokens_per_sec:.1f} tok/s` | `{a.label if a.mean_decode_tokens_per_sec >= b.mean_decode_tokens_per_sec else b.label}` |",
        f"| Total Wall (p50) | `{a.total_wall_stats.p50_ms:.2f} ms` | `{b.total_wall_stats.p50_ms:.2f} ms` | `{comp.wall_winner}` ({comp.wall_factor:.2f}x faster) |",
        f"| Stalls (`>{a.stall_threshold_ms:.0f} ms`) | `{a.total_stalls}` | `{b.total_stalls}` | — |",
    ]
    return "\n".join(lines)


def render_summary_json(summary: BenchmarkSummary) -> str:
    payload = {
        "schema_version": "1.0",
        "mode": "single",
        "summary": summary.to_dict(),
    }
    return json.dumps(payload, indent=2)


def render_comparison_json(comp: ComparisonResult) -> str:
    return json.dumps(comp.to_dict(), indent=2)


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def render_summary_svg(summary: BenchmarkSummary) -> str:
    """Render a shareable dark-mode vector SVG waterfall & ITL card for a single benchmark."""
    ph = summary.median_phases
    itl = summary.itl_stats
    total_ms = max(ph.total_wall_ms, 0.01)

    width = 880
    height = 460
    track_x = 220
    track_w = 460

    phases: list[tuple[str, float, float, str]] = [
        ("DNS + TCP + TLS", 0.0, ph.dns_lookup_ms + ph.tcp_connect_ms + ph.tls_handshake_ms, "#38bdf8"),
        ("HTTP Headers (TTFB)", ph.dns_lookup_ms + ph.tcp_connect_ms + ph.tls_handshake_ms, ph.server_wait_ms, "#60a5fa"),
        ("Prefill -> TTFT", ph.http_ttfb_ms, ph.prefill_wait_ms, "#10b981"),
        ("Reasoning Phase", ph.ttft_ms, ph.thinking_duration_ms, "#a855f7"),
        ("Content Streaming", ph.ttft_ms + ph.thinking_duration_ms, ph.content_duration_ms, "#06b6d4"),
    ]

    bars_svg: list[str] = []
    y_cursor = 178
    for label, start_ms, dur_ms, color in phases:
        x_pos = track_x + (max(0.0, min(start_ms, total_ms)) / total_ms) * track_w
        w_px = max(3.0 if dur_ms > 0 else 1.5, (max(0.0, dur_ms) / total_ms) * track_w)
        if x_pos + w_px > track_x + track_w:
            w_px = max(2.0, track_x + track_w - x_pos)
        bars_svg.append(
            f'    <text x="36" y="{y_cursor + 14}" fill="#cbd5e1" font-size="12.5">{_esc(label)}</text>'
        )
        bars_svg.append(
            f'    <rect x="{track_x}" y="{y_cursor}" width="{track_w}" height="18" rx="4" fill="#1e293b"/>'
        )
        bars_svg.append(
            f'    <rect x="{x_pos:.1f}" y="{y_cursor}" width="{w_px:.1f}" height="18" rx="4" fill="{color}"/>'
        )
        bars_svg.append(
            f'    <text x="{track_x + track_w + 16}" y="{y_cursor + 14}" fill="#f8fafc" font-size="12.5">{_esc(_fmt_ms(dur_ms))}</text>'
        )
        y_cursor += 34

    # ITL percentile mini-bars at bottom
    itl_max = max(itl.p99_ms, itl.max_ms, 0.01)
    itl_specs = [
        ("ITL p50", itl.p50_ms, "#10b981", 60),
        ("ITL p95", itl.p95_ms, "#f59e0b", 320),
        ("ITL p99", itl.p99_ms, "#f97316", 580),
    ]
    itl_svg: list[str] = []
    for p_label, p_val, p_col, x0 in itl_specs:
        pw = max(4.0, (p_val / itl_max) * 140.0)
        itl_svg.append(
            f'    <text x="{x0}" y="388" fill="#94a3b8" font-size="12">{_esc(p_label)}: '
            f'<tspan fill="#f8fafc" font-weight="bold">{p_val:.2f} ms</tspan></text>'
        )
        itl_svg.append(
            f'    <rect x="{x0}" y="398" width="140" height="10" rx="5" fill="#1e293b"/>'
        )
        itl_svg.append(
            f'    <rect x="{x0}" y="398" width="{min(140.0, pw):.1f}" height="10" rx="5" fill="{p_col}"/>'
        )

    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="ttftstat streaming latency waterfall">',
        "  <defs>",
        '    <linearGradient id="ttftBg" x1="0" y1="0" x2="0" y2="1">',
        '      <stop offset="0%" stop-color="#0f172a"/>',
        '      <stop offset="100%" stop-color="#090d16"/>',
        "    </linearGradient>",
        "  </defs>",
        f'  <rect width="{width}" height="{height}" rx="14" fill="url(#ttftBg)" stroke="#1e293b" stroke-width="2"/>',
        '  <g font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">',
        '    <text x="36" y="42" fill="#38bdf8" font-size="18" font-weight="bold">ttftstat</text>',
        f'    <text x="134" y="42" fill="#f8fafc" font-size="15" font-weight="bold">· {_esc(summary.label)}</text>',
        f'    <text x="36" y="64" fill="#94a3b8" font-size="12">Model: {_esc(summary.model)} · Protocol: {_esc(summary.provider)} · Runs: {len(summary.runs)}</text>',
        # KPI Cards
        '    <rect x="36" y="84" width="192" height="62" rx="8" fill="#111827" stroke="#1e293b"/>',
        '    <text x="50" y="105" fill="#94a3b8" font-size="11">MEDIAN TTFT</text>',
        f'    <text x="50" y="132" fill="#10b981" font-size="20" font-weight="bold">{summary.ttft_stats.p50_ms:.2f} ms</text>',
        '    <rect x="242" y="84" width="192" height="62" rx="8" fill="#111827" stroke="#1e293b"/>',
        '    <text x="256" y="105" fill="#94a3b8" font-size="11">ITL JITTER (P50 / P95)</text>',
        f'    <text x="256" y="132" fill="#38bdf8" font-size="18" font-weight="bold">{itl.p50_ms:.1f} / {itl.p95_ms:.1f} ms</text>',
        '    <rect x="448" y="84" width="192" height="62" rx="8" fill="#111827" stroke="#1e293b"/>',
        '    <text x="462" y="105" fill="#94a3b8" font-size="11">THROUGHPUT</text>',
        f'    <text x="462" y="132" fill="#f8fafc" font-size="20" font-weight="bold">{summary.median_tokens_per_sec:.1f} tok/s</text>',
        '    <rect x="654" y="84" width="190" height="62" rx="8" fill="#111827" stroke="#1e293b"/>',
        '    <text x="668" y="105" fill="#94a3b8" font-size="11">TOTAL WALL TIME</text>',
        f'    <text x="668" y="132" fill="#a855f7" font-size="20" font-weight="bold">{ph.total_wall_ms:.1f} ms</text>',
        *bars_svg,
        *itl_svg,
        '    <text x="844" y="440" fill="#64748b" font-size="11" text-anchor="end">Generated by ttftstat (zero-dep Python SSE profiler)</text>',
        "  </g>",
        "</svg>",
    ]
    return "\n".join(svg_lines)


def render_comparison_svg(comp: ComparisonResult) -> str:
    """Render a shareable dark-mode vector SVG side-by-side comparison chart."""
    a = comp.target_a
    b = comp.target_b

    width = 880
    height = 510
    bar_x = 250
    max_bar_w = 430.0

    color_a = "#10b981"  # Emerald
    color_b = "#a855f7"  # Violet

    def _pair_section(
        title: str,
        subtitle: str,
        val_a: float,
        val_b: float,
        unit: str,
        y_top: int,
    ) -> list[str]:
        denom = max(val_a, val_b, 0.001)
        wa = max(6.0, (val_a / denom) * max_bar_w)
        wb = max(6.0, (val_b / denom) * max_bar_w)
        fmt_a = f"{val_a:.1f} {unit}" if unit == "tok/s" else f"{val_a:.2f} {unit}"
        fmt_b = f"{val_b:.1f} {unit}" if unit == "tok/s" else f"{val_b:.2f} {unit}"
        return [
            f'    <text x="36" y="{y_top + 15}" fill="#f8fafc" font-size="13.5" font-weight="bold">{_esc(title)}</text>',
            f'    <text x="36" y="{y_top + 33}" fill="#64748b" font-size="11">{_esc(subtitle)}</text>',
            # Bar A
            f'    <rect x="{bar_x}" y="{y_top}" width="{max_bar_w:.0f}" height="18" rx="4" fill="#1e293b"/>',
            f'    <rect x="{bar_x}" y="{y_top}" width="{wa:.1f}" height="18" rx="4" fill="{color_a}"/>',
            f'    <text x="{bar_x + max_bar_w + 14:.0f}" y="{y_top + 13}" fill="#10b981" font-size="12.5" font-weight="bold">{_esc(fmt_a)}</text>',
            # Bar B
            f'    <rect x="{bar_x}" y="{y_top + 24}" width="{max_bar_w:.0f}" height="18" rx="4" fill="#1e293b"/>',
            f'    <rect x="{bar_x}" y="{y_top + 24}" width="{wb:.1f}" height="18" rx="4" fill="{color_b}"/>',
            f'    <text x="{bar_x + max_bar_w + 14:.0f}" y="{y_top + 37}" fill="#c084fc" font-size="12.5" font-weight="bold">{_esc(fmt_b)}</text>',
        ]

    sections: list[str] = []
    sections.extend(
        _pair_section(
            "TTFT (Median)",
            "Time to first token (lower is better)",
            a.ttft_stats.p50_ms,
            b.ttft_stats.p50_ms,
            "ms",
            116,
        )
    )
    sections.extend(
        _pair_section(
            "ITL p50 (Median Cadence)",
            "Inter-token latency p50 (lower is better)",
            a.itl_stats.p50_ms,
            b.itl_stats.p50_ms,
            "ms",
            184,
        )
    )
    sections.extend(
        _pair_section(
            "ITL p95 (Tail Jitter)",
            "95th-percentile token interval (lower is better)",
            a.itl_stats.p95_ms,
            b.itl_stats.p95_ms,
            "ms",
            252,
        )
    )
    sections.extend(
        _pair_section(
            "ITL p99 (Extreme Tail)",
            "99th-percentile spike bound (lower is better)",
            a.itl_stats.p99_ms,
            b.itl_stats.p99_ms,
            "ms",
            320,
        )
    )
    sections.extend(
        _pair_section(
            "Streaming Throughput",
            "End-to-end tokens/sec (higher is better)",
            a.median_tokens_per_sec,
            b.median_tokens_per_sec,
            "tok/s",
            388,
        )
    )

    clean_headline = comp.headline.replace("`", "")

    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="ttftstat head-to-head streaming benchmark chart">',
        "  <defs>",
        '    <linearGradient id="cmpBg" x1="0" y1="0" x2="0" y2="1">',
        '      <stop offset="0%" stop-color="#0f172a"/>',
        '      <stop offset="100%" stop-color="#090d16"/>',
        "    </linearGradient>",
        "  </defs>",
        f'  <rect width="{width}" height="{height}" rx="14" fill="url(#cmpBg)" stroke="#1e293b" stroke-width="2"/>',
        '  <g font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">',
        '    <text x="36" y="42" fill="#38bdf8" font-size="18" font-weight="bold">ttftstat compare</text>',
        '    <text x="218" y="42" fill="#cbd5e1" font-size="14">· Head-to-Head LLM &amp; SSE Streaming Benchmark</text>',
        # Legend pills
        f'    <rect x="36" y="62" width="14" height="14" rx="3" fill="{color_a}"/>',
        f'    <text x="58" y="74" fill="#f8fafc" font-size="12.5" font-weight="bold">{_esc(a.label)}</text>',
        f'    <text x="{66 + len(a.label) * 8}" y="74" fill="#94a3b8" font-size="12">({_esc(a.model)})</text>',
        f'    <rect x="430" y="62" width="14" height="14" rx="3" fill="{color_b}"/>',
        f'    <text x="452" y="74" fill="#f8fafc" font-size="12.5" font-weight="bold">{_esc(b.label)}</text>',
        f'    <text x="{460 + len(b.label) * 8}" y="74" fill="#94a3b8" font-size="12">({_esc(b.model)})</text>',
        '    <line x1="36" y1="92" x2="844" y2="92" stroke="#1e293b" stroke-width="1.5"/>',
        *sections,
        # Summary footer pill
        '    <rect x="36" y="452" width="808" height="38" rx="8" fill="#111827" stroke="#1e293b"/>',
        f'    <text x="54" y="476" fill="#34d399" font-size="12.5" font-weight="bold">Summary: <tspan fill="#f8fafc">{_esc(clean_headline)}</tspan></text>',
        "  </g>",
        "</svg>",
    ]
    return "\n".join(svg_lines)
