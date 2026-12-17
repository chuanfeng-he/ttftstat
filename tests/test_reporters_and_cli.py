"""Tests for terminal, Markdown, JSON, SVG reporters, and CLI commands."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from ttftstat.cli import main
from ttftstat.mock_server import EphemeralSSEServer
from ttftstat.models import ComparisonResult
from ttftstat.probe import ProbeConfig, run_benchmark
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


def test_terminal_reporter_respects_no_color(monkeypatch: pytest.MonkeyPatch) -> None:
    with EphemeralSSEServer(speed_scale=0.05) as server:
        summary = run_benchmark(ProbeConfig(url=server.url_for("cloud-reasoning")), runs=1)

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    colored = render_summary_terminal(summary, no_color=False)
    assert "\033[" in colored
    assert "Phase Waterfall Timeline" in colored

    plain = render_summary_terminal(summary, no_color=True)
    assert "\033[" not in plain

    monkeypatch.setenv("NO_COLOR", "1")
    env_plain = render_summary_terminal(summary, no_color=False)
    assert "\033[" not in env_plain


def test_markdown_and_json_reporters_schema() -> None:
    with EphemeralSSEServer(speed_scale=0.05) as server:
        sum_a = run_benchmark(ProbeConfig(url=server.url_for("fast-local")), runs=2, label="local-a")
        sum_b = run_benchmark(ProbeConfig(url=server.url_for("cloud-reasoning")), runs=2, label="cloud-b")

    comp = ComparisonResult.from_summaries(sum_a, sum_b)
    md_single = render_summary_markdown(sum_a)
    assert "| **TTFT (First Token)** |" in md_single

    md_cmp = render_comparison_markdown(comp)
    assert "> **Summary:**" in md_cmp
    assert "`local-a`" in md_cmp

    js_single = json.loads(render_summary_json(sum_a))
    assert js_single["schema_version"] == "1.0"
    assert js_single["summary"]["run_count"] == 2

    js_cmp = json.loads(render_comparison_json(comp))
    assert js_cmp["comparison"]["ttft_winner"] == "local-a"
    assert "\033[" not in render_comparison_terminal(comp, no_color=True)


def test_svg_exporters_and_repo_assets_are_valid_xml() -> None:
    with EphemeralSSEServer(speed_scale=0.05) as server:
        # Include XML-special characters in label to verify escaping
        sum_a = run_benchmark(
            ProbeConfig(url=server.url_for("fast-local")),
            runs=1,
            label='fast<fp8>&"v1"',
        )
        sum_b = run_benchmark(
            ProbeConfig(url=server.url_for("cloud-reasoning")),
            runs=1,
            label="cloud-r1",
        )

    svg_single = render_summary_svg(sum_a)
    root_single = ET.fromstring(svg_single)
    assert root_single.tag.endswith("svg")

    comp = ComparisonResult.from_summaries(sum_a, sum_b)
    svg_cmp = render_comparison_svg(comp)
    root_cmp = ET.fromstring(svg_cmp)
    assert root_cmp.tag.endswith("svg")

    repo_root = Path(__file__).resolve().parents[1]
    for svg_name in ("demo.svg", "comparison-chart.svg"):
        asset_path = repo_root / "assets" / svg_name
        assert asset_path.is_file(), f"Missing SVG asset: {svg_name}"
        parsed_asset = ET.fromstring(asset_path.read_text(encoding="utf-8"))
        assert parsed_asset.tag.endswith("svg")


def test_cli_single_url_and_compare_against_loopback(tmp_path: Path) -> None:
    out_json = tmp_path / "single.json"
    out_svg = tmp_path / "cmp.svg"
    out_md = tmp_path / "cmp.md"

    with EphemeralSSEServer(speed_scale=0.05) as server:
        rc_single = main(
            [
                server.url_for("fast-local"),
                "-n",
                "2",
                "--format",
                "json",
                "-o",
                str(out_json),
            ]
        )
        assert rc_single == 0
        parsed = json.loads(out_json.read_text(encoding="utf-8"))
        assert parsed["summary"]["run_count"] == 2

        rc_cmp = main(
            [
                "compare",
                server.url_for("fast-local"),
                server.url_for("cloud-reasoning"),
                "-n",
                "2",
                "--label-a",
                "vllm-fp8",
                "--label-b",
                "cloud-r1",
                "--format",
                "markdown",
                "--svg",
                str(out_svg),
                "-o",
                str(out_md),
            ]
        )
        assert rc_cmp == 0
        assert out_svg.is_file()
        assert "vllm-fp8" in out_md.read_text(encoding="utf-8")


def test_cli_demo_subcommand_and_error_handling(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    demo_out = tmp_path / "demo.json"
    rc = main(["demo", "--profile", "fast-local", "-n", "1", "--format", "json", "-o", str(demo_out)])
    assert rc == 0
    data = json.loads(demo_out.read_text(encoding="utf-8"))
    assert data["summary"]["label"] == "fast-local"

    # Empty invocation returns exit code 2 with helpful demo hint
    rc_empty = main([])
    assert rc_empty == 2

    # Malformed -H flag must not echo secret payloads
    secret_candidate = "dummy_secret_value_00000000"
    rc_bad_hdr = main(["--demo", "-H", f"Authorization {secret_candidate}"])
    assert rc_bad_hdr == 2
    captured = capsys.readouterr()
    assert secret_candidate not in captured.err
    assert secret_candidate not in captured.out


def test_cli_demo_terminal_combined_showcase(tmp_path: Path) -> None:
    out_txt = tmp_path / "showcase.txt"
    out_svg = tmp_path / "showcase.svg"
    rc = main(["--demo", "-n", "1", "--no-color", "--svg", str(out_svg), "-o", str(out_txt)])
    assert rc == 0
    rendered = out_txt.read_text(encoding="utf-8")
    assert "Phase Waterfall Timeline" in rendered
    assert "ttftstat compare" in rendered
    assert out_svg.is_file()


def test_cli_compare_demo_json(tmp_path: Path) -> None:
    out_json = tmp_path / "cmp_demo.json"
    rc = main(
        [
            "compare",
            "--demo",
            "--profile-a",
            "fast-local",
            "--profile-b",
            "jittery-edge",
            "-n",
            "1",
            "--format",
            "json",
            "-o",
            str(out_json),
        ]
    )
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["comparison"]["ttft_winner"] == "fast-local"
    assert payload["target_b"]["total_stalls"] >= 1


def test_cli_custom_data_payload_override(tmp_path: Path) -> None:
    out_json = tmp_path / "custom_body.json"
    custom_body = json.dumps({"model": "custom-sim-model", "stream": True, "messages": []})
    with EphemeralSSEServer(speed_scale=0.05) as server:
        rc = main(
            [
                server.url_for("fast-local"),
                "-d",
                custom_body,
                "--format",
                "json",
                "-o",
                str(out_json),
            ]
        )
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["summary"]["run_count"] == 1

