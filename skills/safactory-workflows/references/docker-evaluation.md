# Docker Evaluation Workflow

Use this reference when the user asks to run evaluation for an SAfactory environment in Docker mode. Integration-only requests use `environment-integration.md` and omit evaluation.

Canonical docs:

- `README.md`
- `README_CN.md`
- `docs/guides/evaluation.md`
- `docs/guides/evaluation_CN.md`
- `docs/reference/gateway.md`
- `docs/reference/gateway_CN.md`
- `docs/reference/environments.md`
- `docs/reference/environments_CN.md`
- `docs/reference/configuration.md`
- `docs/reference/configuration_CN.md`

Standard baseline:

- Geo3K is the standard smoke-test environment.
- For other environments, replace `geo3k` paths and model route with the requested environment name.

## Preflight

Check these before running:

- Docker is available and the current user can run `docker build`, `docker run`, and `docker exec`.
- Environment config exists: `env/<env>/<env>_config.yaml`.
- Start config exists: `env/<env>/<env>_start.yaml`.
- Required image, dataset, and runner files are available.
- A Gateway config is ready for the helper to start, or an existing Gateway is reachable at its session root.
- The requested model route key exists in Gateway `llm_routes`.
- Gateway storage and Launcher `--db-path` point to the same backend when telemetry/results are expected in the same DB.
- `rule_evaluator.py` exists if the user expects `--enable-evaluation` reward output.

Do not add private `base_url` or `api_key` values to committed files. Use placeholders when preparing config.

## Command Shape

Use the root README as the command source. For a generic environment:

```bash
python skills/safactory-workflows/scripts/live_smoke.py \
  --gateway-config gateway/config.local.yaml -- \
  --mode docker \
  --agent-config env/<env>/<env>_config.yaml \
  --agent-start-config env/<env>/<env>_start.yaml \
  --gateway-base-url http://127.0.0.1:8000/v1/sessions \
  --llm-model <route_key> \
  --enable-evaluation \
  --job-id <env>-docker-smoke \
  --pool-size 1 --max-workers 1
```

Use a small dataset, small sample count, or smoke-test config when available. Avoid launching a full benchmark unless the user explicitly asks for it.

## Gateway Handling

When Gateway config is needed:

1. Start from `configs/config.gateway.example.yaml`.
2. Copy to `gateway/config.local.yaml` only if the user does not already have a local config or explicitly wants one.
3. Keep route values replaceable:

```yaml
llm_routes:
  YOUR_ROUTE_KEY:
    base_url: http://YOUR_LLM_HOST/v1
    api_key: YOUR_API_KEY
```

4. Ensure `--llm-model` equals the selected route key.

The helper command above starts Gateway, waits for `/readyz`, runs Launcher, and cleans up its own processes on completion/failure/timeout. It uses the configured SQLite URI unless an identical `--db-path` is supplied. No separate terminal is required. If Gateway is already running, verify readiness, the session root, route key, and storage, then invoke `launcher.py` directly. The helper refuses to take over an occupied port.

## Result Checks

After a run, inspect:

- Launcher stdout/stderr for runtime failures.
- Gateway logs for route, session, admission, or upstream errors.
- The configured SQLite DB or storage backend for completed rows.
- Evaluator output and final reward when `--enable-evaluation` is used.

Common failures:

- `--llm-model` does not match a Gateway route key. *(safactory-side: Gateway/launcher configuration)*
- Gateway base URL points to an LLM proxy instead of `/v1/sessions`. *(safactory-side)*
- Docker image or mounted runner path is missing. *(config-side: environment wiring)*
- Gateway and Launcher write to different storage backends. *(safactory-side)*
- Runner exits non-zero for benchmark-level failure instead of returning a failed result. *(env-side: protocol violation)*
- `rule evaluator not found for environment` — `--enable-evaluation` was set but `rule_evaluator.py` is absent; the episode is then marked failed. *(config-side)*

For a fuller symptom → owning-side → first-action table, see the "Failure triage" section of [environment-integration.md](environment-integration.md); `check_environment.py --env env/<name>` performs the static subset automatically.
