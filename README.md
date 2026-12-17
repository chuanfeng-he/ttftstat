<div align="center">

# ttftstat

**`httpstat` meets `hyperfine` for LLM & SSE Streaming APIs**

*Zero-dependency Time-to-First-Token (TTFT), inter-token latency (`p50`/`p95`/`p99`), reasoning-phase timing, and socket-to-stream jitter waterfall profiler.*

[![CI](https://github.com/chuanfeng-he/ttftstat/actions/workflows/ci.yml/badge.svg)](https://github.com/chuanfeng-he/ttftstat/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/chuanfeng-he/ttftstat?color=0ea5e9)](https://github.com/chuanfeng-he/ttftstat/releases)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](pyproject.toml)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0%20(stdlib)-10b981.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

[**English**](README.md) · [**简体中文**](README.zh-CN.md) · [**Changelog**](CHANGELOG.md) · [**Security**](SECURITY.md)

<br/>

<img src="assets/demo.svg" alt="ttftstat terminal waterfall and streaming jitter demo" width="840" />

</div>

---

## Why `ttftstat`?

Standard HTTP benchmarkers (`curl -w`, `httpstat`, `wrk`, `ab`) stop measuring the moment **HTTP 200 headers** arrive — completely blind to what actually determines LLM and Server-Sent Events user experience:

1. **HTTP TTFB ≠ True TTFT**: Modern inference gateways flush `HTTP 200 text/event-stream` headers (and even an empty `{"role": "assistant", "content": ""}` frame) *before* KV-cache prefill completes. `ttftstat` measures exact socket DNS + TCP + TLS + HTTP TTFB **and** waits for the first actual token delta to report true **Time to First Token (TTFT)**.
2. **Reasoning vs. Visible Answer Separation**: Frontier reasoning models (`DeepSeek-R1`, `Claude 3.7+ Extended Thinking`, `vLLM --enable-reasoning`, `OpenAI Responses`, `Ollama thinking`) stream dozens of thinking tokens before the user sees a single answer character. `ttftstat` isolates **Reasoning/Thinking Duration** from **Content Generation Duration**.
3. **Tail Inter-Token Jitter & Stalls (`p50` / `p95` / `p99`)**: Average `tokens/sec` hides KV-cache preemption stalls and multi-tenant batching spikes. `ttftstat` timestamps every SSE/NDJSON frame with `time.perf_counter_ns`, plots an inline **ITL distribution histogram**, flags stalls (`>250 ms`), and exports shareable dark-mode **SVG benchmark charts**.

All in **one pure-stdlib Python package** (`0` third-party runtime dependencies on Python 3.11+).

---

## 5-Second Quickstart (No API Key Required!)

Try the live built-in loopback simulator right now via [`uv`](https://docs.astral.sh/uv/):

```bash
uvx ttftstat --demo
```

Or install globally via `pip` / `uv tool`:

```bash
pip install ttftstat
ttftstat --demo
```

Export a shareable head-to-head vector SVG chart directly from the CLI:

```bash
uvx ttftstat compare --demo --svg comparison-chart.svg
```

<div align="center">
<img src="assets/comparison-chart.svg" alt="ttftstat head-to-head SVG benchmark chart" width="840" />
</div>

---

## Real-World Usage Examples

### 1. OpenAI / DeepSeek / LiteLLM / OpenRouter

`ttftstat` automatically reads `OPENAI_API_KEY` (or any custom variable via `--api-key-env`) without ever logging or echoing your key:

```bash
export OPENAI_API_KEY="your-key-here"
ttftstat https://api.openai.com/v1/chat/completions -m gpt-4o-mini -n 5

# DeepSeek-R1 with automatic reasoning_content phase separation:
ttftstat https://api.deepseek.com/v1/chat/completions \
  -m deepseek-reasoner \
  --api-key-env DEEPSEEK_API_KEY \
  -n 3
```

### 2. Anthropic Claude (Messages API & Extended Thinking)

```bash
export ANTHROPIC_API_KEY="your-key-here"
ttftstat https://api.anthropic.com/v1/messages \
  -m claude-3-7-sonnet-latest \
  -p "Compare speculative decoding and continuous batching." \
  -n 3
```

### 3. Local Ollama (`/api/chat` & `/api/generate` NDJSON)

```bash
ttftstat http://127.0.0.1:11434/api/chat -m qwen2.5:7b -n 5
```

### 4. Head-to-Head Engine Comparison (`vLLM` vs `SGLang` or FP8 vs BF16)

Compare two endpoints `hyperfine`-style across multiple runs and export both a Markdown PR table and a dark-mode SVG chart:

```bash
ttftstat compare \
  http://127.0.0.1:8000/v1/chat/completions \
  http://127.0.0.1:8001/v1/chat/completions \
  --label-a "vllm-fp8" \
  --label-b "vllm-bf16" \
  -m meta-llama/Llama-3.3-70B-Instruct \
  -w 1 -n 5 \
  --svg vllm-fp8-vs-bf16.svg \
  --format markdown -o benchmark.md
```

### 5. Generic Non-LLM Server-Sent Events (`--provider raw-sse`)

Profile *any* FastAPI, Go, Rust, Node.js, or Cloudflare Worker SSE endpoint:

```bash
ttftstat https://sse.example.com/events --provider raw-sse --stall-ms 150
```

---

## Supported Streaming Protocols

| `--provider` | Wire Format | Supported Endpoints & Engines | Reasoning Delta Support |
| :--- | :--- | :--- | :--- |
| `auto` *(default)* | Auto-detected | Infers from URL path/port and live JSON frame schema | Yes |
| `openai` | SSE (`data: {...}`) | OpenAI Chat/Completions/Responses, **vLLM**, **SGLang**, **LiteLLM**, **DeepSeek**, Groq, Together | `delta.reasoning_content`, `delta.reasoning`, `response.reasoning_*` |
| `anthropic` | SSE (`event:` + `data:`) | Anthropic `/v1/messages` | `thinking_delta` + `text_delta` |
| `ollama` | NDJSON / SSE | Ollama `/api/chat` & `/api/generate` | `message.thinking` / `thinking` |
| `raw-sse` | W3C Raw SSE | Any custom `text/event-stream` endpoint | Treats each `data:` dispatch as an event |

---

## CLI Reference

```text
ttftstat [URL] [options]
ttftstat --demo [--profile fast-local|cloud-reasoning|jittery-edge]
ttftstat compare URL_A URL_B [options]
ttftstat compare --demo [--svg chart.svg]
```

| Flag | Description | Default |
| :--- | :--- | :--- |
| `-m, --model MODEL` | Model name sent in request JSON (`--model-a` / `--model-b` in `compare`) | Provider default |
| `-p, --prompt TEXT` | User prompt sent to LLM endpoints | Concise latency prompt |
| `-n, --runs INT` | Measured streaming iterations | `1` (probe) / `3` (`compare`, `--demo`) |
| `-w, --warmup INT` | Warmup runs executed and discarded before measurement | `0` |
| `--provider NAME` | `auto`, `openai`, `anthropic`, `ollama`, or `raw-sse` | `auto` |
| `--api-key-env VAR` | Environment variable holding bearer/API key (never logged or echoed) | Auto (`OPENAI_API_KEY` / `ANTHROPIC_API_KEY`) |
| `-H, --header KEY:VAL` | Custom HTTP header (repeatable; sensitive headers auto-redacted) | `[]` |
| `-d, --data JSON` | Explicit raw JSON request payload override | Auto-built |
| `--stall-ms FLOAT` | Inter-token stall detection threshold in milliseconds | `250.0` |
| `--svg PATH` | Export shareable dark-mode vector SVG benchmark chart | None |
| `--format FMT` | `terminal`, `markdown`, or `json` | `terminal` |
| `-o, --output FILE` | Write report to `FILE` instead of `stdout` | `stdout` |
| `--no-color` | Disable ANSI colors (also respects `NO_COLOR=1`) | `False` |

---

## GitHub Actions Integration

Benchmark staging deployments or self-hosted inference PRs and publish live Markdown latency tables directly to `$GITHUB_STEP_SUMMARY`:

```yaml
- name: Profile LLM streaming TTFT & tail jitter
  uses: chuanfeng-he/ttftstat@v0.1.0
  with:
    url: https://staging-llm.example.com/v1/chat/completions
    model: Qwen/Qwen2.5-7B-Instruct
    runs: "5"
    api-key-env: STAGING_LLM_API_KEY
    svg-file: ttft-waterfall.svg
    json-file: ttft-metrics.json
  env:
    STAGING_LLM_API_KEY: ${{ secrets.STAGING_LLM_API_KEY }}
```

---

## Architecture

```mermaid
flowchart LR
    A["CLI / GitHub Action"] --> B["Monotonic Socket Probe<br/>DNS · TCP · TLS · HTTP TTFB"]
    B --> C["Line-Streaming Reader<br/>time.perf_counter_ns()"]
    C --> D["Universal Parser<br/>OpenAI · Anthropic · Ollama · Raw SSE"]
    D --> E["Phase & Percentiles Engine<br/>TTFT · Thinking · ITL p50/p95/p99 · Stalls"]
    E --> F["Terminal Waterfall / Hyperfine Compare / Markdown / JSON / Vector SVG"]
```

---

## Security & Credential Privacy

- **Never Echoes Secrets**: `Authorization`, `x-api-key`, `Cookie`, URL userinfo, sensitive query keys (`?api_key=...`), and upstream HTTP error bodies are automatically redacted.
- **Zero Telemetry**: Connects strictly to the target endpoint you specify (or `127.0.0.1` in `--demo` mode). See [`SECURITY.md`](SECURITY.md).

## Contributing & License

- Contributions welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md).
- Released under the [MIT License](LICENSE).
