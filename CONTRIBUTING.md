# Contributing to ttftstat

Thank you for helping make LLM and SSE streaming performance observable, reproducible, and dependency-free!

## Development Setup

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
```

## Quality Gates

Every pull request must pass strict linting, static type checking, and offline integration tests before submission:

```bash
ruff check src tests
mypy
pytest -v
```

## Engineering & Privacy Rules

1. **Stdlib-Only Runtime**: Do not introduce external runtime dependencies (`httpx`, `aiohttp`, `rich`, `click`, `tiktoken`, etc.). All socket probing, TLS wrapping, SSE parsing, and terminal/SVG rendering live directly on the Python standard library.
2. **Offline Loopback Testing**: All tests under `tests/` must use `EphemeralSSEServer` bound to `127.0.0.1` ephemeral ports with zero external internet access.
3. **Strict Privacy Hygiene**:
   - Configure a privacy-safe Git commit email (`<id>+<handle>@users.noreply.github.com`).
   - Use synthetic safe placeholders (`alice`, `dummy_token_placeholder_00000000`, `127.0.0.1`, `api.example.com`) in tests and documentation — never commit real workstation paths, local OS usernames, internal IPs, or real API keys.
