# Changelog

All notable changes to `ttftstat` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-17

### Added
- **Nanosecond Socket-to-Stream Probe (`ttftstat.probe`)**: Monotonic `time.perf_counter_ns` measurement of DNS lookup, TCP connect, TLS handshake, HTTP response headers TTFB, prefill wait, true **Time to First Token (TTFT)**, **Reasoning/Thinking Phase Duration**, **Content Streaming Duration**, and total wall time.
- **Universal Streaming Protocol Parser (`ttftstat.sse_parsers`)**: Zero-dependency streaming chunk decoders for OpenAI / vLLM / SGLang / LiteLLM / DeepSeek SSE (Chat Completions, Completions, and Responses API with `reasoning_content`), Anthropic Messages SSE (`thinking_delta` + `text_delta`), Ollama NDJSON (`/api/chat`, `/api/generate`), and generic Raw SSE endpoints.
- **Tail-Jitter & Stall Analytics (`ttftstat.models`)**: Exact linear-interpolated Inter-Token Latency percentiles (`min`, `p50`, `p90`, `p95`, `p99`, `max`, `mean ± stdev`), post-TTFT decode throughput (`tok/s`), and configurable stall detection (`--stall-ms`, default `250.0 ms`).
- **Built-In Loopback SSE Simulator (`ttftstat.mock_server`)**: Zero-dependency threaded `127.0.0.1` `EphemeralSSEServer` with `fast-local`, `cloud-reasoning`, and `jittery-edge` profiles powering instant `uvx ttftstat --demo` and `ttftstat compare --demo` showcases without API keys.
- **Multi-Format Exporters (`ttftstat.reporters`)**: `NO_COLOR`-aware ANSI/Unicode phase waterfall + ITL histogram, `hyperfine`-style head-to-head comparison tables, GitHub-Flavored Markdown, JSON, and shareable dark-mode vector SVG benchmark charts (`--svg`).
- **Security & CI Integration**: Strict `--api-key-env` secret loading, automatic header/URL/error credential redaction, composite GitHub Action (`action.yml`), and multi-OS CI/Release workflows.
