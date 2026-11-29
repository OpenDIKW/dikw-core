---
trigger: glob
globs: "**/src/dikw_core/providers/**,**/src/dikw_core/auth_cli.py,**/src/dikw_core/logging.py,**/src/dikw_core/telemetry.py,**/src/dikw_core/config.py,**/src/dikw_core/server/app.py,**/src/dikw_core/client/cli_app.py,**/.env.example,**/docs/providers.md,**/docs/observability.md,**/docs/observability/**,**/tests/test_provider*.py,**/tests/test_codex_auth*.py,**/tests/test_auth_cli*.py,**/tests/test_config*.py,**/tests/test_logging*.py,**/tests/test_telemetry*.py,**/tests/test_engine_op_spans*.py,**/tests/test_synth_observability*.py"
---

# Runtime operations: providers, secrets, logging, and telemetry

Read these rules before changing providers, `ProviderConfig`, secrets, `.env.example`, logging, spans, metrics, or telemetry bootstrap.

## Providers and secrets

- **Config-driven key env vars**: `ProviderConfig` requires `llm_api_key_env` and `embedding_api_key_env` naming the env vars each provider reads; no hardcoded key names and no silent fallbacks — an unset named var must fail loud at call time naming the var.
- **Secrets vs config**: `.env` holds secrets only (never hardcoded or committed; `.env`/`.env.*` gitignored except `.env.example`); non-secret settings (URLs, models, dims, batch sizes, labels) belong in `dikw.yml`.
- **`openai_codex` OAuth exception**: does not read an env API key; stores per-base ChatGPT OAuth tokens in `<base>/.dikw/auth.json` (isolated from `~/.codex/auth.json` to avoid refresh-token rotation conflicts), bootstrapped via `dikw auth login openai-codex` or `dikw auth import openai-codex` and auto-refreshed before calls. Details: `docs/providers.md`.

## Logging and telemetry

- **Logging env vars**: `DIKW_LOG_LEVEL` (default `INFO`) and `DIKW_LOG_FORMAT` (`text` default; `json` with `trace_id`/`span_id`/`service` and `extra` passthrough) remain env vars (not `dikw.yml`) because CLI parsing precedes base loading.
- **`init_logging()` contract**: must stay idempotent and clamp `httpx`, `httpcore`, and `urllib3` to `WARNING`; OTel `LoggingInstrumentor` runs with `enable_log_auto_instrumentation=False` so `init_logging` keeps formatter/handler ownership.
- **Optional OTel seam**: `[otel]` is an optional extra, off by default. Engine code must emit spans/metrics only through `telemetry.py` (`get_tracer`/`get_meter`, `gen_ai_span`/`op_span`/`traced_op`/`task_span`, `record_*`, `dikw.*`/`gen_ai.*` keys) — never `import opentelemetry` directly. `telemetry.py` may import only `opentelemetry` + stdlib (never `server`/FastAPI).
- **Entry-only bootstrap & safety**: only entry points bootstrap the SDK (server lifespan via `configure_telemetry`, `dikw client` CLI root via `configure_client_telemetry_from_env`), never engine code. `OTEL_SDK_DISABLED` is the kill switch; telemetry/metric failures must log at debug and never propagate into engine operations. Cookbook: `docs/observability.md`.
