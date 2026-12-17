<div align="center">

# ttftstat

**专为大模型与 SSE 流式接口打造的 `httpstat` + `hyperfine` 延迟剖析器**

*零第三方依赖的真实首字延迟（TTFT）、逐 Token 抖动分位数（`p50`/`p95`/`p99`）、深度思考阶段（Reasoning）耗时拆分与全链路瀑布图工具。*

[![CI](https://github.com/chuanfeng-he/ttftstat/actions/workflows/ci.yml/badge.svg)](https://github.com/chuanfeng-he/ttftstat/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/chuanfeng-he/ttftstat?color=0ea5e9)](https://github.com/chuanfeng-he/ttftstat/releases)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](pyproject.toml)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0%20(stdlib)-10b981.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

[**English**](README.md) · [**简体中文**](README.zh-CN.md) · [**更新日志**](CHANGELOG.md) · [**安全策略**](SECURITY.md)

<br/>

<img src="assets/demo.svg" alt="ttftstat 终端流式瀑布图与抖动直方图演示" width="840" />

</div>

---

## 为什么需要 `ttftstat`？

传统 HTTP 测速工具（`curl -w`、`httpstat`、`wrk`）在收到 **HTTP 200 响应头**的那一刻就停止计时，完全无法观测大模型与 SSE 流式服务最核心的三大体验瓶颈：

1. **HTTP TTFB 不等于真实首字延迟（True TTFT）**：现代推理网关通常在 KV-Cache 预填充（Prefill）尚未完成时就先行刷新 `HTTP 200 text/event-stream` 响应头，甚至先发送一条空的 `{"role": "assistant", "content": ""}` 心跳帧。`ttftstat` 在底层 `socket` + `ssl` 精确测量 DNS、TCP、TLS、HTTP TTFB 的同时，严格等待**首个非空 Token 增量**到达才记录真实 **TTFT**。
2. **深度思考（Reasoning）与正文输出耗时精准剥离**：`DeepSeek-R1`、`Claude Extended Thinking`、`vLLM --enable-reasoning`、`Ollama thinking` 等推理模型在输出首个可见回答字符前会持续流式输出思维链 Token。`ttftstat` 原生自动识别并独立统计 **Reasoning / Thinking 耗时**与**正文生成耗时**。
3. **逐 Token 长尾抖动与卡顿检测（`p50` / `p95` / `p99`）**：平均 `tok/s` 会掩盖多租户批处理抢占导致的流式顿挫。`ttftstat` 以纳秒单调时钟（`time.perf_counter_ns`）记录每一帧到达间隔，在终端直接绘制 **ITL 分布直方图**、标记超过阈值的卡顿（`>250ms`），并支持一键导出深色矢量 **SVG 对比图表**。

全套功能基于 **Python 标准库纯原生实现**（Python 3.11+ 运行时第三方依赖为 **0**）。

---

## 5 秒极速体验（无需任何 API Key！）

借助内置的 `127.0.0.1` 本地回环流式模拟器，通过 [`uv`](https://docs.astral.sh/uv/) 一行命令即可查看完整瀑布图与双模型对比：

```bash
uvx ttftstat --demo
```

或使用 `pip` 安装并生成可嵌入 GitHub README / PR 的矢量对比图：

```bash
pip install ttftstat
ttftstat compare --demo --svg comparison-chart.svg
```

<div align="center">
<img src="assets/comparison-chart.svg" alt="ttftstat 双端点矢量对比图" width="840" />
</div>

---

## 实战场景示例

### 1. OpenAI / DeepSeek / LiteLLM / 各类兼容网关

自动从环境变量读取密钥，绝不在终端、日志、JSON 或报错信息中回显任何明文 Token：

```bash
export OPENAI_API_KEY="your-key-here"
ttftstat https://api.openai.com/v1/chat/completions -m gpt-4o-mini -n 5

# 测试 DeepSeek-R1（自动拆分 reasoning_content 思考耗时与正文生成耗时）：
ttftstat https://api.deepseek.com/v1/chat/completions \
  -m deepseek-reasoner \
  --api-key-env DEEPSEEK_API_KEY \
  -n 3
```

### 2. Anthropic Claude（原生支持 `thinking_delta` 与 `text_delta`）

```bash
export ANTHROPIC_API_KEY="your-key-here"
ttftstat https://api.anthropic.com/v1/messages -m claude-3-7-sonnet-latest -n 3
```

### 3. 本地 Ollama 流式推理（`/api/chat` 与 `/api/generate`）

```bash
ttftstat http://127.0.0.1:11434/api/chat -m qwen2.5:7b -n 5
```

### 4. `hyperfine` 风格双推理引擎 / 量化精度横评（例如 `vLLM` FP8 vs BF16）

```bash
ttftstat compare \
  http://127.0.0.1:8000/v1/chat/completions \
  http://127.0.0.1:8001/v1/chat/completions \
  --label-a "vllm-fp8" \
  --label-b "vllm-bf16" \
  -m Qwen/Qwen2.5-72B-Instruct \
  -w 1 -n 5 \
  --svg fp8-vs-bf16.svg \
  --format markdown -o benchmark.md
```

### 5. 任意通用 Server-Sent Events 接口剖析（`--provider raw-sse`）

```bash
ttftstat https://sse.example.com/events --provider raw-sse --stall-ms 150
```

---

## 安全与隐私保障

- **全自动凭据脱敏**：所有 `Authorization`、`x-api-key`、`Cookie` 请求头、URL 参数中的密钥以及上游 HTTP 4xx/5xx 错误响应均经过严格自动脱敏处理。
- **零遥测、零外发**：仅连接用户显式指定的目标 URL（`--demo` 仅绑定本机回环 `127.0.0.1` 随机端口）。详见 [`SECURITY.md`](SECURITY.md)。

## 开源协议

MIT License — 详见 [`LICENSE`](LICENSE)。
