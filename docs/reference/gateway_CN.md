# Gateway

Safactory 的模型流量都经过 `gateway`。Gateway 提供 OpenAI 与 Anthropic 兼容端点，将 model 名映射到静态或动态注册的上游 route，把 telemetry 写入与 `launcher.py` 相同的存储后端，并执行 `max_steps` 等 session 级限制。

## 启动 Gateway

先创建本地配置：

```bash
cp configs/config.gateway.example.yaml configs/config.gateway.local.yaml
```

替换为自己的 route key 和上游模型端点：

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

运行：

```bash
python -m gateway --config configs/config.gateway.local.yaml
```

Gateway 默认将服务日志写入 `logs/gateway.log`。可以用 `SAFACTORY_GATEWAY_LOG_PATH` 覆盖。

## 容器部署（`Dockerfile.gateway`）

生产与集群环境可使用根目录的 `Dockerfile.gateway` 构建镜像（内置 `requirements-cloud.txt` 依赖，暴露端口 `8000`，声明 `/data`、`/app/logs`、`/app/results` 卷）：

```bash
docker build -f Dockerfile.gateway -t safactory-gateway:latest .
docker run -d --name safactory-gateway -p 8000:8000 \
  -v $(pwd)/configs/config.gateway.local.yaml:/app/configs/gateway.yaml:ro \
  -v $(pwd)/.env:/app/configs/.env:ro \
  -v $(pwd)/data:/data \
  safactory-gateway:latest
```

入口脚本 `scripts/docker-entrypoint.sh` 会自动加载 `/app/configs/.env`（可用 `SAFACTORY_ENV_FILE` 覆盖，且会覆盖容器同名环境变量），随后以 `exec python -B -u -m gateway --config "${SAFACTORY_GATEWAY_CONFIG:-/app/configs/gateway.yaml}"` 启动进程以确保 Python 直接接收 `SIGTERM`。Cloud GPFS 模式下需将 GPFS 目录以相同路径读写挂载到容器中；SQLite 持久化可将 `storage_config.db_url` 设为 `sqlite:///data/env_trajs.db`。

## 端点

默认 `base_session_path: /v1/sessions` 时，gateway 暴露以下端点：

| 端点 | 用途 |
|------|------|
| `GET /healthz` | 存活检查。 |
| `GET /readyz` | 就绪检查，返回 `storage_type`、`storage_config` 和 `max_steps`。 |
| `GET /metrics` | Prometheus 风格指标，包括 admission、telemetry 和 route inflight。 |
| `POST /v1/chat/completions` | 标准 OpenAI 兼容 chat completions 透传，不绑定 session。 |
| `POST /v1/responses` | 标准 OpenAI 兼容 responses 透传，不绑定 session。 |
| `GET /v1/models` | OpenAI 风格模型列表，返回当前已注册的所有 route key。 |
| `POST /v1/sessions/{session_id}/chat/completions` | Session 级 chat completions，是 agent runtime 主要使用的端点。 |
| `POST /v1/sessions/{session_id}/responses` | Session 级 responses 端点。 |
| `POST /v1/sessions/{session_id}/v1/messages` | Session 级 Anthropic Messages 端点；自动将 Anthropic 请求消息规范化为 chat-completions JSON 写入 telemetry。 |
| `GET /v1/sessions/{session_id}` | 查看 gateway session 状态。 |
| `POST /v1/sessions/{session_id}/close` | 发起或轮询 session close；`closing` 响应包含 `Retry-After`。 |
| `GET /v1/sessions/{session_id}/latest-success-step?model=...` | 返回该 session/model 已观测到的最大 HTTP 200 step ID。 |
| `POST /v1/sessions/{session_id}/clean` | 幂等清理 closed session 的 Gateway 内存状态。 |
| `POST /v1/model-routes` | 动态注册模型 route（需提供 `Idempotency-Key` header，发布前会并发探测所有 API key）。 |
| `GET /v1/model-routes` | 查看当前已注册的模型 route（支持 `?model=<key>` 过滤）。 |
| `PUT /v1/model-routes/{route_id}/api-keys` | 替换并重新探测指定动态 route 的 `api_key` 列表。 |
| `DELETE /v1/model-routes/{route_id}` | 删除动态注册的 route（返回 `204`）。 |

Session 级请求会把轨迹行关联到 Safactory 的 `session_id`。

## Route Key、多 Key 轮询与动态路由

`llm_routes` 是 route key 到上游端点的映射，`api_key` 支持 `null`、单个字符串或字符串列表：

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

- **多 Key 轮询与故障摘除**：配置多个 `api_key` 时，Gateway 每次从可用 key 中随机选择；遇到认证或额度耗尽错误时会自动禁用失效 key，并在同一请求租约内切换到其余可用 key 重试。
- **Anthropic 思考模式**：`anthropic_interleaved_thinking`（默认 `true`）控制 Anthropic `/v1/messages` 转发时是否启用 interleaved thinking。
- **上游代理配置**：可在顶层配置 `upstream_http_proxy` 与 `upstream_no_proxy`（默认放行 `127.0.0.1`、`localhost`）控制上游模型请求是否经由 HTTP 代理。
- **动态路由注册**：通过 `POST /v1/model-routes`（携带 `Idempotency-Key`，请求体包含 `model`、`base_url`、`api_key` 及可选 `probe_endpoint`：`chat/completions` / `responses` / `messages`）可在不重启 Gateway 的情况下在线注册或通过 `PUT /v1/model-routes/{route_id}/api-keys` 轮换密钥。探测与注册超时由 `route_probe_timeout_s`（默认 `15.0`）和 `route_registration_timeout_s`（默认 `120.0`）控制。

请求体里的 `model` 必须是其中一个 key。对于 `launcher.py` 来说，`--llm-model dsv4pro` 必须匹配 `gateway.config.llm_routes.dsv4pro`。

如果 `AIEVOBOX_GATEWAY_CONFIG` 指向 gateway 配置文件，`launcher.py` 会在启动前校验 `--llm-model`。

## 存储必须与 Launcher 一致

使用 SQLite 时，gateway 和 launcher 必须使用同一个 DB：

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

`launcher.py` 启动时会调用 `GET /readyz`，如果 gateway storage 与 launcher storage 不一致会提前失败，避免 evaluator 读到空轨迹或不完整轨迹。

使用 cloud storage 时，两个进程都应使用 `storage_type: cloud`，并配置 `wt-data-platform-sdk` 所需的三个环境变量（`WT_SDK_LANDING_DB_URI`、`WT_SDK_SERVING_DB_URI`、`WT_SDK_ENV_CONFIG_DB_URI`）与 `WT_SDK_PROFILE`，详见 [Cloud (GPFS + S3) + LanceDB 存储](../guides/S3+LanceDB-storage_CN.md)。

## Telemetry 与请求日志

Gateway telemetry 会写入 `session_steps`，并设置 `is_trainable = false`。请求侧历史保存在 `messages`，当前输出保存在 `response`，事件元数据保存在 `meta_json`。

相关配置：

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

`telemetry.mode: strict` 表示 telemetry 写入失败时请求也 fail closed。`best_effort` 表示 telemetry 失败时请求仍可继续。

在 `storage_type: cloud` 且 `telemetry.async_cloud_writes: true`（默认开启）时，telemetry 会进入按 session 分片的有界队列并按批次异步落盘；`writer_count` 控制后台写入协程数（代码默认 `4`，`configs/config.gateway.example.yaml` 示例为 `1`），`flush_interval_ms` 代码默认 `100`（示例配置为 `10000`）。

`request_log.body_limit_bytes: 0` 会在 JSONL 请求日志中记录完整请求和响应体。如需减少敏感信息暴露，可以设置正数限制或关闭 request log。

## Session 生命周期

1. Agent runtime 从 `launcher.py` 收到 `SimulationStartRequest`。
2. Runtime 调用 `POST /v1/sessions/{session_id}/chat/completions`、`/responses` 或 `/v1/messages`。
3. Gateway 解析 session，尽量绑定到环境行，路由请求并写入 telemetry。
4. Rollout 结束后，`launcher.py` 调用 `POST /v1/sessions/{session_id}/close`；Gateway 在内存中把 session 标为 `closing`，拒绝新的 admission，并返回 HTTP 200 和 `Retry-After: 10`。
5. Launcher 按指数退避轮询，直到 Gateway 排空在途请求并刷新 telemetry 后返回 `closed`，或达到总超时；两种情况都会继续 evaluation。
6. Reward commit 使用 launcher 的 model 查询 `latest-success-step`，按 session/model/step 读取 DB；目标行不可见时按 10 秒间隔重试三次，之后降级为只选 `meta_json.status_code` 为 200 的最大 step。
7. Reward commit 完成且环境行 `finished` 更新成功后，Manager 调用 `clean`，释放该 session 在 Resolver、Telemetry 和 Storage 中的缓存。

Gateway 侧由 `session_close_timeout_s`（默认 `90`）和 `session_close_retry_after_s`（默认 `10`）控制关闭时序。Close 协调状态只保存在内存中。

如果 `max_steps` 为非负数，模型在该 session 中达到步数上限后，gateway 会返回 synthetic stop。

## 常用检查

```bash
curl http://127.0.0.1:8000/readyz
curl http://127.0.0.1:8000/metrics
curl http://127.0.0.1:8000/v1/sessions/<session-id>
```

常见启动失败：

| 现象 | 常见原因 |
|------|----------|
| `gateway is not reachable` | Gateway 没启动，或 `--gateway-base-url` host/port 写错。 |
| `gateway SQLite DB does not match launcher --db-path` | `storage_config.db_url` 与 `--db-path` 不一致。 |
| `gateway model route(s) are not configured` | `--llm-model` 不在 `llm_routes` 中。 |
| 上游 401 或 404 | route 的 `api_key`、`base_url` 或上游模型命名不正确。 |
