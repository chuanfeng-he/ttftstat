# AGENTS.md — ttftstat

Canonical engineering instructions for AI coding agents (OpenAI Codex, Claude Code, Cursor, GitHub Copilot, Gemini).

## Project Overview

`ttftstat` is a zero-dependency Python (`>=3.10`) streaming latency profiler (`httpstat` meets `hyperfine` for LLM and Server-Sent Events APIs) that measures:

1. **Socket-to-Token Phase Waterfall (`src/ttftstat/probe.py`, `src/ttftstat/models.py`)**: Nanosecond-resolution (`time.perf_counter_ns`) DNS lookup, TCP connect, TLS handshake, HTTP headers TTFB, **TTFT (Time to First Token)**, **Reasoning/Thinking Phase Duration**, **Content Streaming Duration**, and total wall time.
2. **Universal Streaming Protocol Decoding (`src/ttftstat/sse_parsers.py`)**: Zero-dependency parsers for OpenAI / vLLM / SGLang / LiteLLM / DeepSeek SSE, Anthropic Messages SSE (`thinking_delta` + `text_delta`), Ollama NDJSON (`/api/chat`, `/api/generate`), and generic Raw SSE endpoints.
3. **Offline Loopback Simulator & Visual Reporters (`src/ttftstat/mock_server.py`, `src/ttftstat/reporters.py`, `src/ttftstat/cli.py`)**: Threaded `127.0.0.1` `EphemeralSSEServer` powering `ttftstat --demo` and deterministic offline tests, plus `NO_COLOR`-aware ANSI terminal waterfalls, `hyperfine`-style head-to-head comparison tables, Markdown, JSON, and dark-mode vector SVG charts.

## Verified Directory Layout

- `src/ttftstat/` — Core data models, universal SSE/NDJSON parsers, low-level socket probe, loopback simulator, reporters, and CLI.
- `tests/` — Offline deterministic `pytest` unit and loopback socket integration test suite.
- `assets/` — Showcase terminal waterfall (`assets/demo.svg`) and benchmark comparison (`assets/comparison-chart.svg`) vector graphics.
- `action.yml` — Composite GitHub Action for automated CI streaming latency regression checks.

## Verification Commands

```bash
pytest -v
ruff check src tests
mypy
```

## Mandatory Guardrails

- **Zero Runtime Dependencies on Python 3.11+**: Keep runtime strictly on Python standard library (`tomli` backport allowed only for Python `<3.11`).
- **100% Offline Tests**: All automated tests in `tests/` must run exclusively against `EphemeralSSEServer` on `127.0.0.1` with zero external network requests.
- **Credential & Workstation Privacy**: Never echo `Authorization`, `x-api-key`, or raw API tokens in terminal, JSON, Markdown, SVG, or error outputs. Never embed developer home paths, local OS usernames, hostnames, internal IPs, or personal emails in code, tests, fixtures, or SVGs.
