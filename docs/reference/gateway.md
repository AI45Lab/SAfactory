# Gateway

Safactory v2 routes all model traffic through `gateway`. The gateway exposes OpenAI- and Anthropic-compatible endpoints, maps model names to static or dynamically registered upstream routes, records telemetry into the same storage backend used by `launcher.py`, and enforces per-session limits such as `max_steps`.

## Start The Gateway

Create a local config first:

```bash
cp configs/config.gateway.example.yaml configs/config.gateway.local.yaml
```

Use your own route keys and upstream model endpoints:

```yaml
listen_host: 0.0.0.0
listen_port: 8000
base_session_path: /v1/sessions
max_steps: -1

storage_type: sqlite
storage_config:
  db_url: sqlite://env_trajs.db

llm_routes:
  geo3k_model:
    base_url: http://YOUR_LLM_HOST/v1
    api_key: YOUR_API_KEY
    supports_stream: true
    max_concurrency: 64
```

Run it:

```bash
python -m gateway --config configs/config.gateway.local.yaml
```

The gateway writes its service log to `logs/gateway.log` by default. Override that path with `SAFACTORY_GATEWAY_LOG_PATH`.

## Container Deployment (`Dockerfile.gateway`)

For cluster or production deployments, build from the root `Dockerfile.gateway` (installs `requirements-cloud.txt`, exposes port `8000`, declares volumes `/data`, `/app/logs`, `/app/results`):

```bash
docker build -f Dockerfile.gateway -t safactory-gateway:latest .
docker run -d --name safactory-gateway -p 8000:8000 \
  -v $(pwd)/configs/config.gateway.local.yaml:/app/configs/gateway.yaml:ro \
  -v $(pwd)/.env:/app/configs/.env:ro \
  -v $(pwd)/data:/data \
  safactory-gateway:latest
```

`scripts/docker-entrypoint.sh` sources `/app/configs/.env` (override via `SAFACTORY_ENV_FILE`; values override same-name container env vars) and executes `python -B -u -m gateway --config "${SAFACTORY_GATEWAY_CONFIG:-/app/configs/gateway.yaml}"` via `exec` so Python receives `SIGTERM` directly. In Cloud GPFS mode, mount the GPFS directories read/write at the exact same paths inside the container; for SQLite persistence, set `storage_config.db_url: sqlite:///data/env_trajs.db`.

## Endpoints

With the default `base_session_path: /v1/sessions`, the gateway exposes:

| Endpoint | Purpose |
|----------|---------|
| `GET /healthz` | Liveness probe. |
| `GET /readyz` | Readiness probe. Includes `storage_type`, `storage_config`, and `max_steps`. |
| `GET /metrics` | Prometheus-style metrics for admission, telemetry, and route inflight counts. |
| `POST /v1/chat/completions` | Standard OpenAI-compatible chat completions passthrough without session binding. |
| `POST /v1/responses` | Standard OpenAI-compatible responses passthrough without session binding. |
| `GET /v1/models` | OpenAI-style model listing of all currently registered route keys. |
| `POST /v1/sessions/{session_id}/chat/completions` | Session-scoped chat completions. This is the main endpoint used by agent runtimes. |
| `POST /v1/sessions/{session_id}/responses` | Session-scoped responses endpoint. |
| `POST /v1/sessions/{session_id}/v1/messages` | Session-scoped Anthropic Messages endpoint; normalizes Anthropic request history to chat-completions JSON for telemetry. |
| `GET /v1/sessions/{session_id}` | Gateway session status. |
| `POST /v1/sessions/{session_id}/close` | Start or poll session close. A `closing` response includes `Retry-After`. |
| `GET /v1/sessions/{session_id}/latest-success-step?model=...` | Largest HTTP-200 step ID observed for the session and model. |
| `POST /v1/sessions/{session_id}/clean` | Idempotently clear a closed session from Gateway memory. |
| `POST /v1/model-routes` | Dynamically register a model route (requires `Idempotency-Key` header; probes all keys concurrently before publishing). |
| `GET /v1/model-routes` | List registered model routes (supports optional `?model=<key>` filter). |
| `PUT /v1/model-routes/{route_id}/api-keys` | Replace and re-probe `api_key` values for a dynamic route. |
| `DELETE /v1/model-routes/{route_id}` | Delete a dynamically registered route (returns `204`). |

Session-scoped requests are what make trajectory rows attach to a Safactory `session_id`.

## Route Keys, Multi-Key Rotation, and Dynamic Routes

`llm_routes` maps each route key to an upstream endpoint. `api_key` accepts `null`, a single string, or a list of strings:

```yaml
llm_routes:
  dsv4pro:
    base_url: http://10.0.0.10:8182/v1
    api_key:
      - YOUR_API_KEY_1
      - YOUR_API_KEY_2
    supports_stream: true
    max_concurrency: 256
    anthropic_interleaved_thinking: true
```

- **Multi-key rotation & failover**: When multiple `api_key` entries are configured, Gateway picks randomly among available keys; if a key fails authentication or exhausts quota, Gateway disables it and retries with another available key under the same request lease.
- **Anthropic interleaved thinking**: `anthropic_interleaved_thinking` (default `true`) controls interleaved thinking when forwarding Anthropic `/v1/messages` requests.
- **Upstream proxy**: Top-level `upstream_http_proxy` and `upstream_no_proxy` (defaulting to bypass `127.0.0.1` and `localhost`) control HTTP proxy routing to upstream providers.
- **Dynamic route API**: Register routes without restarting via `POST /v1/model-routes` (with `Idempotency-Key` header and JSON body `model`, `base_url`, `api_key`, plus optional `probe_endpoint`: `chat/completions` | `responses` | `messages`) or rotate keys via `PUT /v1/model-routes/{route_id}/api-keys`. Probe and registration deadlines are controlled by `route_probe_timeout_s` (default `15.0`) and `route_registration_timeout_s` (default `120.0`).

The request body `model` must be one of these keys. For `launcher.py`, this means `--llm-model dsv4pro` must match `gateway.config.llm_routes.dsv4pro`.

If `AIEVOBOX_GATEWAY_CONFIG` points to the gateway config file, `launcher.py` validates `--llm-model` before starting.

## Storage Must Match Launcher

For SQLite, gateway and launcher must use the same DB:

```yaml
# configs/config.gateway.local.yaml
storage_type: sqlite
storage_config:
  db_url: sqlite://env_trajs.db
```

```bash
python launcher.py \
  --db-path sqlite://env_trajs.db \
  --gateway-base-url http://127.0.0.1:8000/v1/sessions \
  --llm-model geo3k_model \
  ...
```

At startup, `launcher.py` calls `GET /readyz` and fails early if gateway storage does not match the launcher storage settings. This prevents evaluators from reading an empty or partial trajectory DB.

For cloud storage, start both processes with `storage_type: cloud` and configure the three `wt-data-platform-sdk` URIs (`WT_SDK_LANDING_DB_URI`, `WT_SDK_SERVING_DB_URI`, `WT_SDK_ENV_CONFIG_DB_URI`) and `WT_SDK_PROFILE`; see [Cloud (GPFS + S3) + LanceDB Storage](../guides/S3+LanceDB-storage.md).

## Telemetry And Request Logs

Gateway telemetry writes rows into `session_steps` with `is_trainable = false`. Request-side history is stored in `messages`, the current output in `response`, and event metadata in `meta_json`.

Relevant config:

```yaml
telemetry:
  mode: strict
  loss_policy: fail_closed
  capture_payload: full
  payload_sample_rate: 1.0
  redact_sensitive_fields: true
  batch_size: 200
  flush_interval_ms: 10000
  async_cloud_writes: true
  writer_count: 1

request_log:
  enabled: true
  path: logs/gateway_requests.jsonl
  max_bytes: 104857600
  backup_count: 5
  body_limit_bytes: 0
```

`telemetry.mode: strict` makes request handling fail closed when telemetry cannot be written. `best_effort` allows requests to proceed when telemetry fails.

When `storage_type: cloud` and `telemetry.async_cloud_writes: true` (default), telemetry is buffered into bounded, session-sharded queues and flushed in batches. `writer_count` controls background writer workers (code default `4`; `configs/config.gateway.example.yaml` sets `1`), and `flush_interval_ms` defaults to `100` in code (`10000` in the example config).

`request_log.body_limit_bytes: 0` records full request and response bodies in the JSONL request log. Increase privacy by setting a positive byte limit or disabling request logs.

## Session Lifecycle

1. An agent runtime receives a `SimulationStartRequest` from `launcher.py`.
2. The runtime calls `POST /v1/sessions/{session_id}/chat/completions`, `/responses`, or `/v1/messages`.
3. Gateway resolves the session, binds it to an environment row if available, routes the request, and enqueues telemetry.
4. `launcher.py` calls `POST /v1/sessions/{session_id}/close`; Gateway marks the in-memory session `closing`, rejects new admission, and returns HTTP 200 with `Retry-After: 10`.
5. Launcher polls with exponential backoff until Gateway drains in-flight requests and flushes telemetry (`closed`), or until the configured total timeout. Evaluation then continues in either case.
6. Reward commit asks `latest-success-step` for the launcher model and reads that session/model/step from the DB. If the row is not yet visible, it retries three times at 10-second intervals, then falls back to the DB's largest step whose `meta_json.status_code` is 200.
7. After reward commit and the successful `finished` update of the environment row, Manager calls `clean` to release the Resolver, Telemetry, and Storage caches for that session.

Gateway-side close timing is controlled by `session_close_timeout_s` (default `90`) and `session_close_retry_after_s` (default `10`). Close coordination state is in memory only.

If `max_steps` is non-negative, the gateway emits a synthetic stop response once a model reaches the configured step budget for that session.

## Useful Checks

```bash
curl http://127.0.0.1:8000/readyz
curl http://127.0.0.1:8000/metrics
curl http://127.0.0.1:8000/v1/sessions/<session-id>
```

Common startup failures:

| Symptom | Likely cause |
|---------|--------------|
| `gateway is not reachable` | Gateway process is not running or `--gateway-base-url` points to the wrong host or port. |
| `gateway SQLite DB does not match launcher --db-path` | `storage_config.db_url` and `--db-path` differ. |
| `gateway model route(s) are not configured` | `--llm-model` is not present in `llm_routes`. |
| Upstream 401 or 404 | Route `api_key`, `base_url`, or upstream model naming is wrong. |
