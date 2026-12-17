"""Command-line interface for ttftstat."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from ttftstat import __version__
from ttftstat.mock_server import BUILTIN_PROFILES, EphemeralSSEServer
from ttftstat.models import ComparisonResult, ProviderName
from ttftstat.probe import ProbeConfig, ProbeError, run_benchmark, scrub_sensitive_text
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

_DEFAULT_PROMPT = "Explain KV-cache prefill vs decode latency in two concise sentences."
_VALID_PROVIDERS: tuple[str, ...] = ("auto", "openai", "anthropic", "ollama", "raw-sse")


def _parse_header_pairs(raw_headers: Sequence[str] | None) -> dict[str, str]:
    """Parse repeatable -H 'Key: Value' flags without echoing credential values on error."""
    parsed: dict[str, str] = {}
    if not raw_headers:
        return parsed
    for item in raw_headers:
        if ":" not in item:
            key_hint = item.strip().split(" ", 1)[0][:24]
            raise ValueError(
                f"Invalid header format near '{key_hint}'; expected 'Header-Name: value'."
            )
        key, _, val = item.partition(":")
        clean_key = key.strip()
        if not clean_key:
            raise ValueError("HTTP header name cannot be empty.")
        parsed[clean_key] = val.strip()
    return parsed


def _add_shared_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-p",
        "--prompt",
        default=_DEFAULT_PROMPT,
        help="User prompt payload sent to LLM streaming endpoints.",
    )
    parser.add_argument(
        "-n",
        "--runs",
        type=int,
        default=None,
        help="Number of measured runs (default: 1 for single probe, 3 for compare/--demo).",
    )
    parser.add_argument(
        "-w",
        "--warmup",
        type=int,
        default=0,
        help="Warmup runs executed and discarded prior to measurement (default: 0).",
    )
    parser.add_argument(
        "--provider",
        choices=_VALID_PROVIDERS,
        default="auto",
        help="Streaming wire protocol parser (default: auto).",
    )
    parser.add_argument(
        "--api-key-env",
        default=None,
        metavar="ENV_VAR",
        help="Environment variable holding API bearer/key token (never logged or echoed).",
    )
    parser.add_argument(
        "-H",
        "--header",
        action="append",
        default=[],
        metavar="KEY:VAL",
        help="Custom HTTP request header (repeatable; sensitive headers are auto-redacted).",
    )
    parser.add_argument(
        "-X",
        "--method",
        default=None,
        help="Explicit HTTP method override (e.g. POST or GET).",
    )
    parser.add_argument(
        "-d",
        "--data",
        default=None,
        help="Explicit raw JSON request body override.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=64,
        help="Max tokens requested in generated LLM payload (default: 64).",
    )
    parser.add_argument(
        "--stall-ms",
        type=float,
        default=250.0,
        help="Inter-token stall detection threshold in milliseconds (default: 250.0).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Socket connect/read timeout in seconds (default: 30.0).",
    )
    parser.add_argument(
        "--svg",
        default=None,
        metavar="SVG_PATH",
        help="Export a shareable dark-mode vector SVG chart to SVG_PATH.",
    )
    parser.add_argument(
        "--format",
        choices=("terminal", "markdown", "json"),
        default="terminal",
        help="Output report format (default: terminal).",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        metavar="FILE",
        help="Write formatted report to FILE instead of stdout.",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI terminal colors (also respects NO_COLOR=1).",
    )


def _build_probe_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ttftstat",
        description=(
            "httpstat meets hyperfine for LLM & SSE streaming APIs — zero-dependency TTFT, "
            "inter-token latency (p50/p95/p99), reasoning-phase timing, and jitter waterfall profiler."
        ),
        epilog=(
            "Examples:\n"
            "  ttftstat --demo\n"
            "  ttftstat compare --demo --svg comparison.svg\n"
            "  ttftstat https://api.openai.com/v1/chat/completions -m gpt-4o-mini -n 3\n"
            "  ttftstat https://api.anthropic.com/v1/messages -m claude-3-7-sonnet-latest\n"
            "  ttftstat http://127.0.0.1:8000/v1/chat/completions -m Qwen/Qwen2.5-7B-Instruct -n 5\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "url",
        nargs="?",
        default=None,
        help="Target HTTP/HTTPS streaming endpoint URL (or 'demo' / 'compare').",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"ttftstat {__version__}",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run an instant offline live benchmark against the built-in loopback SSE simulator.",
    )
    parser.add_argument(
        "--profile",
        choices=tuple(BUILTIN_PROFILES.keys()),
        default=None,
        help="Specific built-in simulator profile for --demo (fast-local, cloud-reasoning, jittery-edge).",
    )
    parser.add_argument(
        "-m",
        "--model",
        default=None,
        help="Model identifier sent in streaming request payload.",
    )
    parser.add_argument(
        "--label",
        default=None,
        help="Friendly display name for the benchmark target.",
    )
    _add_shared_flags(parser)
    return parser


def _build_compare_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ttftstat compare",
        description="Head-to-head TTFT, inter-token jitter (p50/p95/p99), and tok/s comparison across two endpoints.",
    )
    parser.add_argument(
        "url_a",
        nargs="?",
        default=None,
        help="First streaming endpoint URL (Target A).",
    )
    parser.add_argument(
        "url_b",
        nargs="?",
        default=None,
        help="Second streaming endpoint URL (Target B).",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Compare built-in simulated profiles head-to-head on 127.0.0.1 loopback.",
    )
    parser.add_argument(
        "--profile-a",
        choices=tuple(BUILTIN_PROFILES.keys()),
        default="fast-local",
        help="First simulator profile when --demo is active (default: fast-local).",
    )
    parser.add_argument(
        "--profile-b",
        choices=tuple(BUILTIN_PROFILES.keys()),
        default="cloud-reasoning",
        help="Second simulator profile when --demo is active (default: cloud-reasoning).",
    )
    parser.add_argument("-m", "--model", default=None, help="Shared model name for both endpoints.")
    parser.add_argument("--model-a", default=None, help="Model override for Target A.")
    parser.add_argument("--model-b", default=None, help="Model override for Target B.")
    parser.add_argument("--label-a", default=None, help="Display label for Target A.")
    parser.add_argument("--label-b", default=None, help="Display label for Target B.")
    parser.add_argument("--api-key-env-a", default=None, help="API key env var override for Target A.")
    parser.add_argument("--api-key-env-b", default=None, help="API key env var override for Target B.")
    _add_shared_flags(parser)
    return parser


def _write_output(content: str, output_path: str | None) -> None:
    if output_path:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content + "\n", encoding="utf-8")
    else:
        print(content)


def _write_svg(svg_content: str, svg_path: str | None) -> None:
    if not svg_path:
        return
    target = Path(svg_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(svg_content + "\n", encoding="utf-8")


def _run_compare_command(args: argparse.Namespace) -> int:
    headers = _parse_header_pairs(args.header)
    runs = args.runs if args.runs is not None else 3
    if runs < 1:
        raise ValueError("--runs must be >= 1.")
    provider = cast(ProviderName, args.provider)

    if args.demo:
        with EphemeralSSEServer() as server:
            prof_a = args.profile_a
            prof_b = args.profile_b
            cfg_a = ProbeConfig(
                url=server.url_for(prof_a),
                provider=provider,
                model=args.model_a or args.model or BUILTIN_PROFILES[prof_a].model,
                prompt=args.prompt,
                max_tokens=args.max_tokens,
                headers=headers,
                method=args.method,
                data=args.data,
                stall_threshold_ms=args.stall_ms,
                timeout_sec=args.timeout,
            )
            cfg_b = ProbeConfig(
                url=server.url_for(prof_b),
                provider=provider,
                model=args.model_b or args.model or BUILTIN_PROFILES[prof_b].model,
                prompt=args.prompt,
                max_tokens=args.max_tokens,
                headers=headers,
                method=args.method,
                data=args.data,
                stall_threshold_ms=args.stall_ms,
                timeout_sec=args.timeout,
            )
            sum_a = run_benchmark(cfg_a, runs=runs, warmup=args.warmup, label=args.label_a or prof_a)
            sum_b = run_benchmark(cfg_b, runs=runs, warmup=args.warmup, label=args.label_b or prof_b)
    else:
        if not args.url_a or not args.url_b:
            raise ValueError(
                "ttftstat compare requires two URLs (URL_A URL_B) or '--demo'."
            )
        cfg_a = ProbeConfig(
            url=args.url_a,
            provider=provider,
            model=args.model_a or args.model,
            prompt=args.prompt,
            max_tokens=args.max_tokens,
            api_key_env=args.api_key_env_a or args.api_key_env,
            headers=headers,
            method=args.method,
            data=args.data,
            stall_threshold_ms=args.stall_ms,
            timeout_sec=args.timeout,
        )
        cfg_b = ProbeConfig(
            url=args.url_b,
            provider=provider,
            model=args.model_b or args.model,
            prompt=args.prompt,
            max_tokens=args.max_tokens,
            api_key_env=args.api_key_env_b or args.api_key_env,
            headers=headers,
            method=args.method,
            data=args.data,
            stall_threshold_ms=args.stall_ms,
            timeout_sec=args.timeout,
        )
        sum_a = run_benchmark(cfg_a, runs=runs, warmup=args.warmup, label=args.label_a)
        sum_b = run_benchmark(cfg_b, runs=runs, warmup=args.warmup, label=args.label_b)

    comp = ComparisonResult.from_summaries(sum_a, sum_b)
    _write_svg(render_comparison_svg(comp), args.svg)

    if args.format == "json":
        rendered = render_comparison_json(comp)
    elif args.format == "markdown":
        rendered = render_comparison_markdown(comp)
    else:
        rendered = render_comparison_terminal(comp, no_color=args.no_color)

    _write_output(rendered, args.output)
    return 0


def _run_probe_command(args: argparse.Namespace) -> int:
    is_demo = bool(args.demo or args.url == "demo")
    if not is_demo and not args.url:
        raise ValueError(
            "Missing target URL. Pass an endpoint URL or run 'ttftstat --demo' for a live showcase."
        )

    headers = _parse_header_pairs(args.header)
    provider = cast(ProviderName, args.provider)

    if is_demo:
        runs = args.runs if args.runs is not None else 3
        if runs < 1:
            raise ValueError("--runs must be >= 1.")

        primary_prof = args.profile or "cloud-reasoning"
        with EphemeralSSEServer() as server:
            cfg_primary = ProbeConfig(
                url=server.url_for(primary_prof),
                provider=provider,
                model=args.model or BUILTIN_PROFILES[primary_prof].model,
                prompt=args.prompt,
                max_tokens=args.max_tokens,
                headers=headers,
                method=args.method,
                data=args.data,
                stall_threshold_ms=args.stall_ms,
                timeout_sec=args.timeout,
            )
            summary_primary = run_benchmark(
                cfg_primary,
                runs=runs,
                warmup=args.warmup,
                label=args.label or primary_prof,
            )

            # In full interactive showcase mode (no single --profile filter), also run fast-local
            # so `uvx ttftstat --demo` showcases both the phase waterfall AND head-to-head comparison!
            if args.profile is None and args.format == "terminal":
                cfg_fast = ProbeConfig(
                    url=server.url_for("fast-local"),
                    provider=provider,
                    model=BUILTIN_PROFILES["fast-local"].model,
                    prompt=args.prompt,
                    max_tokens=args.max_tokens,
                    headers=headers,
                    stall_threshold_ms=args.stall_ms,
                    timeout_sec=args.timeout,
                )
                summary_fast = run_benchmark(
                    cfg_fast,
                    runs=runs,
                    warmup=args.warmup,
                    label="fast-local",
                )
                comp = ComparisonResult.from_summaries(summary_fast, summary_primary)
                _write_svg(render_comparison_svg(comp), args.svg)
                combined = (
                    render_summary_terminal(summary_primary, no_color=args.no_color)
                    + "\n\n"
                    + render_comparison_terminal(comp, no_color=args.no_color)
                )
                _write_output(combined, args.output)
                return 0

        _write_svg(render_summary_svg(summary_primary), args.svg)
        if args.format == "json":
            _write_output(render_summary_json(summary_primary), args.output)
        elif args.format == "markdown":
            _write_output(render_summary_markdown(summary_primary), args.output)
        else:
            _write_output(render_summary_terminal(summary_primary, no_color=args.no_color), args.output)
        return 0

    runs = args.runs if args.runs is not None else 1
    if runs < 1:
        raise ValueError("--runs must be >= 1.")

    assert args.url is not None
    cfg = ProbeConfig(
        url=args.url,
        provider=provider,
        model=args.model,
        prompt=args.prompt,
        max_tokens=args.max_tokens,
        api_key_env=args.api_key_env,
        headers=headers,
        method=args.method,
        data=args.data,
        stall_threshold_ms=args.stall_ms,
        timeout_sec=args.timeout,
    )
    summary = run_benchmark(cfg, runs=runs, warmup=args.warmup, label=args.label)
    _write_svg(render_summary_svg(summary), args.svg)

    if args.format == "json":
        rendered = render_summary_json(summary)
    elif args.format == "markdown":
        rendered = render_summary_markdown(summary)
    else:
        rendered = render_summary_terminal(summary, no_color=args.no_color)

    _write_output(rendered, args.output)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Main CLI entry point for ttftstat."""
    arg_list = list(sys.argv[1:] if argv is None else argv)

    try:
        if arg_list and arg_list[0] == "compare":
            cmp_parser = _build_compare_parser()
            cmp_args = cmp_parser.parse_args(arg_list[1:])
            return _run_compare_command(cmp_args)

        probe_parser = _build_probe_parser()
        if not arg_list:
            probe_parser.print_help(sys.stderr)
            print(
                "\nTip: Run 'ttftstat --demo' or 'ttftstat compare --demo' for an instant live benchmark!",
                file=sys.stderr,
            )
            return 2

        probe_args = probe_parser.parse_args(arg_list)
        return _run_probe_command(probe_args)
    except ProbeError as exc:
        print(f"ttftstat error: {scrub_sensitive_text(str(exc))}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"ttftstat usage error: {scrub_sensitive_text(str(exc))}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
