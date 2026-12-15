# 配置

Safactory 有几类明确的配置入口：

1. `gateway` 配置：模型 route、telemetry、请求日志和存储。
2. `launcher.py` CLI 参数：调度、存储、模型 route 选择、评测和运行模式。
3. `--agent-config` 指定的 agent config YAML，或 `--agent-root` 下的全部配置。
4. `--agent-start-config` 指定的 agent start config YAML。
5. 可选的 `--rjob-config` 全局 RJob 配置。
6. 可选的 `--sandbox-config` 全局 Sandbox 配置。

`--mode` 支持 `docker`、`rjob` 和 `sandbox`。第三种运行时详见 [Sandbox 模式](../internal/sandbox-mode_CN.md)。

本地 SQLite 运行时，gateway 和 launcher 必须共享同一个 DB URI。

## 最小本地 Geo3K 运行

启动 gateway（配置模板见 `configs/config.gateway.example.yaml`）：

```bash
python -m gateway --config configs/config.gateway.local.yaml
```

运行标准 Geo3K adapter：

```bash
python launcher.py \
  --mode docker \
  --agent-config env/geo3k/geo3k_config.yaml \
  --agent-start-config env/geo3k/geo3k_start.yaml \
  --gateway-base-url http://127.0.0.1:8000/v1/sessions \
  --llm-model geo3k_model \
  --db-path sqlite://env_trajs.db \
  --enable-evaluation \
  --job-id geo3k-docker-smoke \
  --pool-size 1 \
  --max-workers 1 \
  --max-steps 10
```

首次 smoke test 时，如果默认 `geo3k_config.yaml` 指向你本机没有的完整 parquet 数据集，请复制一份本地配置，并改用 `env/geo3k/datasets/geo3k_sample.jsonl`。

## 必要 CLI 参数

| 类别 | 参数 | 默认值 | 说明 |
|------|------|--------|------|
| Job | `--job-id` | 为空时生成 | 写入环境行和轨迹行的标识符。 |
| Runtime | `--mode` | `docker` | 运行时分配器：`docker`、`rjob` 或 `sandbox`。 |
| Config | `--agent-config` | `None` | 单个 agent task YAML 路径。 |
| Config | `--agent-root` | `env` | 未设置 `--agent-config` 时扫描子目录 YAML。无法解析的 YAML 会 warning 后跳过。 |
| Config | `--agent-start-config` | `None` | 定义每个 agent runtime 如何以 Docker、RJob 或 Sandbox 启动。 |
| Config | `--rjob-config` | `config.yaml` | 全局 RJob 连接和鉴权配置。 |
| Config | `--sandbox-config` | `config.yaml` | 全局 OpenSandbox/Brainbox 连接与策略配置。 |
| Storage | `--storage-type` | `sqlite` | `sqlite` 或 `cloud`。 |
| Storage | `--db-path` | SQLite 下为 `sqlite://env_trajs.db` | SQLite DB URI。Cloud 模式会忽略并改用 `wt-data-platform-sdk` 环境变量。 |
| Gateway | `--gateway-base-url` | `http://127.0.0.1:8080/v1/sessions` | Gateway session root。需要按实际 gateway 端口覆盖。 |
| LLM | `--llm-model` | `default` | Agent rollout 使用的 gateway route key。 |
| LLM | `--llm-temperature` | `0.3` | 传给 agent runtime 的采样温度。 |
| Episode | `--max-steps` | `1000` | 传给 runtime request 的最大步数。Gateway `max_steps` 还能额外限制请求数。 |
| Pool | `--pool-size` | `1` | 基础并发。Warm pool size 为 `ceil(pool_size * multiplier)`。 |
| Pool | `--multiplier` | `1.2` | Warm-pool 倍率。 |
| Pool | `--max-workers` | `0` | Worker 数上限。`0` 使用 warm-pool size。 |

## 常用运维与高级 CLI 参数

以下列出最常调整的恢复、Docker 镜像、RL/评测与熔断参数；完整参数清单已归档至 [Launcher 完整 CLI 参考](../archive/configuration-full-cli.md)，也可随时运行 `python launcher.py --help` 查看最新定义：

| 类别 | 参数 | 默认值 | 说明 |
|------|------|--------|------|
| Storage | `--resume` / `--rebuild-table` | `false` | 续跑已有 `job_id` 或删表重建（互斥；Cloud 删除需配合 `--confirm-cloud-delete-job-id` 与生产 `--confirm-production`）。 |
| Storage | `--resume-clean-files-root` | `""` | RJob resume 清理所需的 Launcher 可见结果根目录；仅删除 `<root>/<job_id>/<session_id>`。 |
| Docker | `--docker-image-archive-dir` | `""` | 存放 `<repository>-<tag>.tar[.gz]` 离线镜像归档文件的目录。 |
| Docker | `--cleanup-docker-image` / `--no-cleanup-docker-image` | `false` | 容器结束后是否删除从 `--docker-image-archive-dir` 加载的镜像。 |
| Docker | `--cleanup-docker-container` / `--no-cleanup-docker-container` | `true` | 完成后是否删除 rollout 容器。 |
| Evaluation | `--enable-evaluation` | `false` | Rollout 后运行 evaluator 流程。 |
| RL / Eval | `--rl-group-size` / `--rl-epoch` | `0` / `1` | 覆盖每组 `env_num` / 复制多个 rollout epoch。 |
| RL / Eval | `--repeat-dataset-sequence` | `false` | 在每个 epoch 内按 replica 完整重复一次数据集序列。 |
| RL / Eval | `--stop-after-success-score SCORE` | `None` | 仅 Cloud 模式有效：当已提交评测分数达到该阈值（0–10）时，将同组剩余环境行标为已完成。 |
| Circuit breaker | `--circuit-breaker` / `--no-circuit-breaker` | `true` | 失败/超时超阈值时停止调度。默认参数：`--circuit-breaker-window 300`、`--circuit-breaker-min-samples 300`、`--circuit-breaker-failure-rate 0.99`、`--circuit-breaker-timeout-rate 0.5`、`--circuit-breaker-consecutive-timeouts 5`。 |
| Logging | `--log-dir` / `--run-name` / `--console-log-level` | `logs` / `""` / `INFO` | 控制运行日志目录与输出级别。 |

## Gateway 配置

完整说明见 [Gateway](gateway_CN.md)。最常改的字段如下：

```yaml
listen_port: 8000
base_session_path: /v1/sessions
max_steps: -1
session_close_timeout_s: 90
session_close_retry_after_s: 10
storage_type: sqlite
storage_config:
  db_url: sqlite://env_trajs.db
llm_routes:
  route-key:
    base_url: http://model-server/v1
    api_key: null
    supports_stream: true
    max_concurrency: 256
```

## Agent Config YAML

Agent config YAML 定义任务行。每一行会展开成一个或多个 `job_environments` 记录。

```yaml
environments:
  - env_name: geo3k
    env_image: safactory-geo3k:py311
    env_num: 1
    dataset: ./datasets/geo3k_sample.jsonl
    dataset_load_mode: eager

    env_params:
      task_family: geo3k
      max_turns: 3
      max_images: 1
      echo_images_on_feedback: false
```

| 字段 | 必需 | 说明 |
|------|------|------|
| `env_name` | 是 | Agent/runtime 名称。必须匹配 start config 中的 `agent_name`。 |
| `env_image` | 否 | Docker/RJob 分配时使用的运行时镜像或 image ID。 |
| `env_num` | 否 | 每条 dataset row 的并行拷贝数。必须为正整数。 |
| `dataset` | 否 | JSON、JSONL、YAML 或 parquet 数据路径。相对路径从配置文件所在目录解析。 |
| `dataset_load_mode` | 否 | 默认 `eager`。`parquet_row_ref` 为 parquet 文件保存轻量 row reference。 |
| `dataset_columns` | 否 | 可选的 parquet 列白名单。使用 `parquet_row_ref` 时，仅向 runtime 物化这些列。 |
| `env_params` | 否 | 通过 `SimulationStartRequest.env_params` 传给 runtime 的公开参数。 |

每个 dataset item 会被处理为：

- `env_params.dataset` 设置为 dataset 行。
- 注入 config path、dataset path、dataset name 和 load mode 等内部元数据。
- 基于 `env_name` 和 task index 生成确定性的 `group_id`。

## Agent Start Config YAML

Agent start config 定义某个 `env_name` 的运行时如何启动。

单 agent 写法：

```yaml
agent_name: geo3k

container:
  workdir: /workspace
  runner_entrypoint:
    source: ./
    target: /tmp/safactory-geo3k
    command: "python /tmp/safactory-geo3k/runner.py"
  mounts:
    - source: ./results
      target: /workspace/Safactory/results
      mode: rw
  env:
    PYTHONDONTWRITEBYTECODE: "1"
    NO_PROXY: host.docker.internal,localhost,127.0.0.1,::1
  extra_args:
    - --add-host=host.docker.internal:host-gateway
  idle_command: "tail -f /dev/null"
```

多 agent 写法：

```yaml
agents:
  openclaw:
    container:
      workdir: /workspace
      runner_entrypoint:
        source: ./env/openclaw/runner.mjs
        target: /tmp/runner.mjs
        command: "node /tmp/runner.mjs"
  openrt:
    container:
      workdir: /app
      runner_entrypoint:
        source: ./env/openrt/runner.py
        target: /tmp/runner.py
        command: "python /tmp/runner.py"
```

Docker container 字段：

| 字段 | 说明 |
|------|------|
| `workdir` | `docker exec` 的工作目录。 |
| `runner_entrypoint` | 单个 episode 的 runner entrypoint。`source` 相对 start config 文件解析；本地文件会在 Docker 中挂载、在 RJob 中嵌入；`command` 是每个 episode 执行的命令。 |
| `idle_command` | 让已分配容器保持存活的命令。 |
| `run_command` | 兼容旧配置的命令字段。新配置优先使用 `runner_entrypoint.command`。 |
| `result_mode` | 默认 `json`。`exit_code` 会把 0 exit code 视为成功。 |
| `network`, `platform` | 可选 Docker runtime 设置。 |
| `env` | 注入容器的环境变量。 |
| `mounts` / `volumes` | Docker bind mounts。相对 `source` 路径从当前工作目录解析。 |
| `extra_args` | 额外 `docker run` 参数。 |
| `install_runner_script` | 兼容性布尔字段，默认 `false`。 |

Runtime 会通过 stdin 和 `SAFACTORY_START_REQUEST_JSON` 收到 `SimulationStartRequest`。它必须输出兼容下面结构的 JSON：

```json
{
  "session_id": "env-uuid",
  "status": "succeeded",
  "total_reward": 0.0,
  "step_count": 1,
  "terminated": true,
  "truncated": false,
  "error_text": null,
  "metrics": {}
}
```

## RJob 配置

全局 RJob 设置放在 `config.yaml` 或 `--rjob-config` 指定的文件中：

```yaml
rjob:
  cluster_entry: "https://your-rjob-platform.example"
  namespace: "your-namespace"
  access_key: "replace-me"
  secret_key: "replace-me"
  charged_group: "your-quota"
  gateway_base_url: "http://gateway.example/v1/sessions"
  submit_concurrency: 1
  cleanup_on_finish: true
  no_packaging: true
```

每个 agent 的 RJob 设置放在 `--agent-start-config` 的 `rjob:` 下：

```yaml
rjob:
  name_prefix: openrt
  image_pull_policy: IfNotPresent
  no_packaging: true
  cleanup_on_finish: true
  keep_failed_jobs: true
  starting_timeout_s: 900
  running_timeout_s: 1800
  resources:
    cpu: 1
    gpu: 0
    memory_in_mb: 1024
  affinity:
    random_positive_tags:
      - "node/worker-a.example"
      - "node/worker-b.example"
  mount_config:
    - "gpfs+gpfs://gpfs1/path/data:/app/data"
```

当 `container.runner_entrypoint.source` 指向本地文件时，RJob 模式会自动嵌入该文件。`starting_timeout_s` 限制任务处于 `Starting` 的时间，`running_timeout_s` 从任务进入 `Running` 后开始计时；任一配置缺省时，该阶段沿用原有总超时。支持的 per-agent RJob key 包括连接覆盖、image pull policy、`resources`、`requests`、`env`、`labels`、`annotations`、`affinity`、`mount_config`、`mount`、`before_script`、`depends_on`、用于额外文件的 `embedded_files`、`replicas`、`poll_interval_s`、`starting_timeout_s`、`running_timeout_s`、`termination_grace_period_seconds`、`local_storage_in_mb` 和清理相关 flags。`affinity.random_positive_tags` 会为每个提交的任务独立随机选择一个候选 tag，但不会探测节点当前的剩余资源。

## 常用环境变量

| 变量 | 用途 |
|------|------|
| `AIEVOBOX_GATEWAY_CONFIG` | 可选路径，`launcher.py` 用它在启动前校验模型 route key。 |
| `SAFACTORY_GATEWAY_LOG_PATH` | Gateway 服务日志路径。 |
| `AIEVOBOX_SQLITE_BULK_INSERT_BATCH_SIZE` | 覆盖 SQLite 后台环境行插入 batch size。 |
| `AIEVOBOX_SQLITE_BULK_INSERT_PAUSE_S` | SQLite 后台插入 batch 之间的暂停时间。 |

## 常见问题

| 现象 | 处理方式 |
|------|----------|
| `unrecognized arguments: --env-config` | v2 使用 `--agent-config`，不再使用旧的 `--env-config`。 |
| `unrecognized arguments: --llm-base-url` | 模型端点配置在 Gateway 的 `llm_routes` 中；launcher 仅通过 `--llm-model` 指定 route key。 |
| Gateway 与 launcher 启动正常但 evaluator 读不到行 | 检查 Gateway 的 `storage_config.db_url` 是否与 launcher 的 `--db-path` 完全一致。 |
| Docker runtime 无法访问本机 localhost 上的 Gateway | 在 `extra_args` 中添加 `--add-host=host.docker.internal:host-gateway`，并在 runtime 内使用下发的 Gateway session URL。 |
