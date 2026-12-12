# Launcher Full CLI Reference (Archive)

本文档归档 `launcher.py`（定义于 `args.py`）的完整 CLI 参数清单与默认值，用于深度排查或自动化脚本核对。日常常用参数与 YAML 配置说明请参见 [配置（中文）](../reference/configuration_CN.md) 或 [Configuration (EN)](../reference/configuration.md)；实时参数帮助可随时运行：

```bash
python launcher.py --help
```

---

## Job、Runtime 与配置入口

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--job-id` | `""`（为空时自动生成） | 写入环境行和轨迹行的仿真任务标识符。 |
| `--mode` | `docker` | 运行时分配器：`docker`、`rjob` 或 `sandbox`。 |
| `--rjob-config` | `config.yaml` | 全局 RJob 连接和鉴权 YAML 配置文件。 |
| `--sandbox-config` | `config.yaml` | 全局 OpenSandbox/Brainbox 连接与策略 YAML 配置文件。 |
| `--agent-config` | `None` | 单个 agent task YAML 路径。 |
| `--agent-start-config` | `None` | 定义每个 agent runtime 在 Docker、RJob 或 Sandbox 下启动方式的 YAML。 |
| `--agent-root` | `env` | 未设置 `--agent-config` 时扫描子目录 YAML 的根目录。 |

## Storage 与 Resume / Rebuild

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--storage-type` | `sqlite` | 存储后端：`sqlite` 或 `cloud`。 |
| `--db-path` | `None`（SQLite 默认 `sqlite://env_trajs.db`） | SQLite 存储 URI；Cloud 模式忽略此参数，改用 `wt-data-platform-sdk` 环境变量配置。 |
| `--rebuild-table` / `--no-rebuild-table` | `false` | 删除当前 `job_id` 的环境行和 landing 轨迹后重头运行；不可与 `--resume` 同时使用，Cloud 模式需通过安全门校验。 |
| `--resume` | `false` | 续跑已有 `job_id`，跳过已完成环境并删除未完成环境的旧 landing 行；Cloud 模式需通过安全门校验。 |
| `--resume-clean-files-root` | `""` | RJob resume 清理所需的 Launcher 可见结果根目录；仅删除 `<root>/<job_id>/<session_id>` 目录。 |
| `--confirm-cloud-delete-job-id` | `""` | Cloud resume/rebuild 删除 landing 行前必须精确确认的 `job_id`。 |
| `--confirm-production` | `false` | 解析出的 Cloud 目标为生产表/生产 profile 时必须提供的额外确认。 |
| `--disable-buffer` | `enable_buffer=true` | 禁用缓冲写入（默认启用）。 |
| `--buffer-size` | `100` | 写入缓冲区容量。 |
| `--flush-interval` | `5.0` | 写入缓冲刷新间隔（秒）。 |

## 并发池与 Docker 运行时

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--pool-size` | `1` | 基础并发 lease 池大小；warm pool 大小为 `ceil(pool_size * multiplier)`。 |
| `--multiplier` | `1.2` | Warm-pool 倍率。 |
| `--max-workers` | `0` | Worker 数上限；`0` 表示使用 warm-pool 大小。 |
| `--docker-bin` | `docker` | Docker 可执行文件名称或路径。 |
| `--docker-pull-policy` | `never` | Docker 镜像拉取策略：`never` 或 `always`。 |
| `--docker-image-archive-dir` | `""` | 存放 `<repository>-<tag>.tar[.gz]` Docker 镜像归档文件的目录。 |
| `--cleanup-docker-image` / `--no-cleanup-docker-image` | `false` | 容器结束后是否删除从 `--docker-image-archive-dir` 加载的镜像。 |
| `--docker-startup-concurrency` | `8` | Docker 启动操作最大并发数。 |
| `--cleanup-docker-container` / `--no-cleanup-docker-container` | `true` | Rollout/评测完成后是否删除 Docker 容器；调试时可用 `--no-cleanup-docker-container` 保留。 |
| `--cleanup-stale-docker-containers` / `--no-cleanup-stale-docker-containers` | `true` | 启动前是否清理同 `job_id` 的残留 Safactory Docker 容器。 |

## Gateway、LLM、Evaluation 与 RL

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--gateway-base-url` | `http://127.0.0.1:8080/v1/sessions` | Gateway session 根路径（需与 Gateway 实际监听端口一致）。 |
| `--max-steps` | `1000` | 传给 runtime 请求的最大步数预算（Gateway `max_steps` 可做额外请求级限制）。 |
| `--llm-model` | `default` | Agent rollout 使用的 Gateway route key。 |
| `--llm-temperature` | `0.3` | 传给 agent runtime 的采样温度。 |
| `--rl-group-size` | `0` | 覆盖每个 YAML 环境组的 `env_num`。 |
| `--rl-epoch` | `1` | 为多个 rollout epoch 复制环境配置。 |
| `--repeat-dataset-sequence` | `false` | 在每个 epoch 内为每个 replica 完整生成一次数据集的所有行。 |
| `--stop-after-success-score SCORE` | `None` | 仅 Cloud 模式有效：当已提交评测分数达到该阈值（0–10）时，将同组剩余环境行标记为已完成。 |
| `--enable-evaluation` | `false` | Rollout 结束后启用 evaluator 流程；关闭时 rollout 后立即按 `--cleanup-docker-container` 释放容器。 |

## 超时控制（通用与 Docker）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--agent-start-timeout-s` | `600.0` | 容器内 agent runtime 内层超时（秒）。 |
| `--agent-start-timeout-grace-s` | `120.0` | 外层 runner 额外超时预算（秒）。 |
| `--container-refill-timeout-s` | `300.0` | 释放已完成运行时资源并补充新资源的最大时间（秒）。 |
| `--row-wait-timeout-s` | `60.0` | Refill 时等待新 DB 行的最大时间（秒）。 |
| `--row-fetch-timeout-s` | `30.0` | 单次 scheduler DB fetch 的最大时间（秒）。 |
| `--gateway-close-timeout-s` | `120.0` | 轮询 Gateway session close 完成状态的总超时（秒）。 |
| `--gateway-close-retries` | `1` | 已弃用的兼容参数；close 轮询由 `--gateway-close-timeout-s` 控制。 |
| `--gateway-close-retry-backoff-s` | `10.0` | Gateway session close 初始重试退避时间（秒，上限 40 秒）。 |
| `--shutdown-timeout-s` | `120.0` | Launcher 关闭与容器清理的最大时间（秒）。 |
| `--docker-command-timeout-s` | `300.0` | Manager 执行 Docker 生命周期命令的默认超时（秒）。 |
| `--docker-start-timeout-s` | `300.0` | Docker run/copy 启动超时（秒）。 |
| `--docker-remove-timeout-s` | `120.0` | Docker rm 超时（秒）。 |
| `--docker-stop-timeout-s` | `10.0` | `docker stop` 强制删除前的优雅等待时间（秒）。 |
| `--docker-inspect-timeout-s` | `10.0` | 容器清理期间 `docker inspect` 超时（秒）。 |
| `--docker-remove-retries` | `3` | 释放容器时 stop/inspect/rm 的重试次数。 |
| `--docker-remove-retry-delay-s` | `2.0` | 容器删除重试之间的间隔（秒）。 |
| `--docker-lifecycle-timeout-s` | `60.0` | 可选 per-container cleanup 和 healthcheck 命令超时（秒）。 |

## 熔断器（Circuit Breaker）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--circuit-breaker` / `--no-circuit-breaker` | `true` | 最近 rollout 失败或超时超过阈值时停止调度新 episode。 |
| `--circuit-breaker-window` | `300` | 滑动窗口大小。 |
| `--circuit-breaker-min-samples` | `300` | 触发熔断所需的最小样本数。 |
| `--circuit-breaker-failure-rate` | `0.99` | 失败率阈值。 |
| `--circuit-breaker-timeout-rate` | `0.5` | 超时率阈值。 |
| `--circuit-breaker-consecutive-timeouts` | `5` | 连续超时次数阈值。 |

## 日志（Logging）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--log-dir` | `logs` | 运行日志根目录。 |
| `--run-name` | `""` | 可选运行日志目录前缀。 |
| `--console-log-level` | `INFO` | 控制台日志级别。 |
| `--file-log-level` | `DEBUG` | 文件日志级别。 |
| `--log-backup-count` | `20` | 保留的最近日志目录数。 |
| `--debug-log` | `false` | 启用部分存储调试日志。 |
