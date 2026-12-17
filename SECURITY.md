# Security Policy

## Security & Credential Protection Principles

`ttftstat` benchmarks live production LLM and SSE endpoints that frequently require API keys or bearer tokens. Protecting credentials against accidental exposure in terminal logs, CI step summaries, JSON exports, or shared SVG charts is a first-class invariant:

- **Environment-First Secret Loading**: Use `--api-key-env VAR_NAME` (or standard `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` environment variables) so secrets never appear in shell history or process argument tables (`ps`).
- **Zero Credential Persistence**: Outbound `Authorization` and `x-api-key` headers exist transiently in memory only until the HTTP request headers are written to the socket, after which the header buffer is cleared.
- **Automatic Header, URL & Error Redaction**: Sensitive headers (`Authorization`, `x-api-key`, `Cookie`, `*token*`, `*secret*`), URL userinfo (`user:pass@`), sensitive query parameters (`?api_key=...`), and upstream HTTP 4xx/5xx error bodies are automatically scrubbed before rendering or logging.
- **Zero Telemetry & Zero Third-Party Runtime Dependencies**: `ttftstat` connects strictly to the endpoint URL you specify (or `127.0.0.1` in `--demo` mode). It includes zero analytics, zero telemetry, and zero third-party runtime packages on Python 3.11+.

## Supported Versions

| Version | Supported |
| ------- | --------- |
| `0.1.x` | Yes       |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities (such as credential redaction bypasses or SVG XML injection) via public GitHub issues.

Instead, use **GitHub Private Vulnerability Reporting** (`Security` tab -> `Report a vulnerability` on `https://github.com/chuanfeng-he/ttftstat`) with:

1. Affected `ttftstat` version and Python runtime version.
2. Minimal sanitized reproduction steps (never include real API keys or personal workstation paths).
3. Impact assessment and suggested remediation if available.

Maintainers acknowledge vulnerability reports within **48 hours** and aim to publish verified fixes within **7 days**.
