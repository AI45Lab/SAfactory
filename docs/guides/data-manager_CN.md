# 数据管理器

Safactory v2 通过 `core.data_manager` 记录任务环境行与轨迹 session 行。默认本地后端为 SQLite（`sqlite://env_trajs.db`）；`cloud` 模式通过 `wt-data-platform-sdk` 使用 GPFS（`landing` / `env-config`）与 S3（`serving`）三角色 URI 配置，详见 [Cloud (GPFS + S3) + LanceDB 存储](S3+LanceDB-storage_CN.md)。

使用 SQLite 时，这两处必须一致：

```yaml
# gateway config
storage_type: sqlite
storage_config:
  db_url: sqlite://env_trajs.db
```

```bash
# launcher.py
--storage-type sqlite --db-path sqlite://env_trajs.db
```

## 存储后端

| 后端 | 用途 | 说明 |
|------|------|------|
| `sqlite` | 本地开发、smoke test、单机评测。 | 自包含 DB 文件。Gateway 和 launcher 必须使用同一 URI。 |
| `cloud` | 集群 / RJob / Sandbox 大规模运行。 | `--db-path` 会被忽略；使用 `wt-data-platform-sdk` 的 `WT_SDK_LANDING_DB_URI`、`WT_SDK_SERVING_DB_URI`、`WT_SDK_ENV_CONFIG_DB_URI` 与 `WT_SDK_PROFILE`（`test` 对应 `landing_test` / `env_test`，`production` 对应 `wt_landing`）。 |

默认启用缓冲写入。调试写入顺序时可用 `--disable-buffer` 关闭。

## 表结构

### `job_environments`

每个被调度的环境实例一行。

| 字段 | 含义 |
|------|------|
| `id` | 自增主键。 |
| `job_id` | Launcher run 标识。 |
| `env_id` | Session/environment UUID。对应 `session_steps.session_id`。 |
| `env_name` | Adapter 名，例如 `openclaw` 或 `openrt`。 |
| `env_params` | 展开后的公开 runtime 参数，包含 `dataset`。 |
| `image` | 来自 `env_image` 的 runtime 镜像。 |
| `group_id` | RL grouping 使用的确定性 group 标识。 |
| `finished` | Scheduler 是否标记该行完成。 |
| `is_deleted` | YAML config 变化后的软删除标记。 |
| `created_at` | 创建时间。 |

### `session_steps`

每个 gateway inference、直接轨迹 step 或 evaluation summary 一行。Session close 不修改数据行；评测完成后，`RewardCommitter` 将最终奖励和完成状态 upsert 到最后一个成功轨迹 step。

| 字段 | 含义 |
|------|------|
| `id` | 自增主键。 |
| `record_id` | 跨后端统一的行唯一标识，用于精确更新。 |
| `session_id` | Session UUID。匹配 `job_environments.env_id`。 |
| `step_id` | Session 内 step 索引。Gateway telemetry 使用请求序列号。 |
| `env_name` | Adapter 名。Gateway 解析环境行后可能 patch 该字段。 |
| `llm_model` | 与该行关联的 gateway route key 或 model name。 |
| `group_id` | RL group 标识。 |
| `job_id` | Launcher run 标识。 |
| `messages` | JSON 序列化的请求侧对话历史。 |
| `request` | 当前 step 的原始或规范化 provider 请求。 |
| `response` | 当前 step 的原始或规范化 assistant 响应/action。 |
| `step_reward` | 单行奖励。Evaluation commit 会把最终分数写到这里。 |
| `reward` | 累计奖励。Evaluation commit 也会写入最终分数。 |
| `meta_json` | 统一 JSON 元数据。Gateway/evaluation 事件中包含 `event_type`。 |
| `is_terminal` | 该行是否终止 session。 |
| `is_truncated` | 是否因截断终止。 |
| `is_session_completed` | Session 是否对 reader/evaluator sealed。 |
| `is_trainable` | RL Buffer Server 是否读取该行。 |
| `created_at` | 创建时间。 |

## 行类型

通常通过 `meta_json.event_type` 和 `is_trainable` 判断行类型。

| 类型 | 标记 | 可训练 | 产生方 |
|------|------|--------|--------|
| Gateway inference | `event_type = gateway_inference` | 通常为 `false`；reward commit 可能将有效轨迹行标成 trainable。 | `gateway.storage` telemetry。 |
| Evaluation summary | `event_type = evaluation_summary` | `false` | 没有 trainable row 时由 `RewardCommitter` 写入。 |
| Runtime/direct step | 没有特殊 event type | 记录为 trainable 时为 `true` | 自定义 runtime 或 data manager 调用方。 |

Evaluator 和 RL Buffer Server 会有意忽略非 trainable event 行。

## 查询示例

列出最近环境行：

```bash
sqlite3 env_trajs.db "
  SELECT id, job_id, env_id, env_name, group_id, finished, created_at
  FROM job_environments
  ORDER BY id DESC
  LIMIT 20;"
```

列出最近 session 行：

```bash
sqlite3 env_trajs.db "
  SELECT id, session_id, step_id, env_name, llm_model, step_reward, reward,
         is_terminal, is_session_completed, is_trainable, created_at
  FROM session_steps
  ORDER BY id DESC
  LIMIT 20;"
```

查看 gateway event type：

```bash
sqlite3 env_trajs.db "
  SELECT id, session_id, step_id,
         json_extract(meta_json, '$.event_type') AS event_type,
         json_extract(meta_json, '$.status_code') AS status_code,
         json_extract(meta_json, '$.total_latency_ms') AS total_latency_ms
  FROM session_steps
  WHERE meta_json IS NOT NULL
  ORDER BY id DESC
  LIMIT 20;"
```

查看单个 session：

```bash
sqlite3 env_trajs.db "
  SELECT id, step_id, step_reward, reward, is_terminal,
         is_session_completed, is_trainable, created_at
  FROM session_steps
  WHERE session_id = '<session-id>'
  ORDER BY step_id, id;"
```

找出 RL Buffer Server 会消费的行：

```bash
sqlite3 env_trajs.db "
  SELECT id, session_id, step_id, env_name, group_id, step_reward, is_truncated
  FROM session_steps
  WHERE job_id = '<job-id>' AND is_trainable = 1
  ORDER BY id
  LIMIT 50;"
```

汇总最终分数：

```bash
sqlite3 env_trajs.db "
  SELECT env_name, COUNT(*) AS completed_rows, AVG(step_reward) AS avg_score
  FROM session_steps
  WHERE is_session_completed = 1 AND is_trainable = 1
  GROUP BY env_name;"
```

## 训练数据用途

`rl/buffer_server.py` 通过 `fetch_done_steps_with_context` 读取完成行：

| Buffer 字段 | 来源 |
|-------------|------|
| `messages` | `session_steps.messages` 加 assistant `response`。 |
| `reward` | `session_steps.step_reward`。 |
| `instance_id` | `session_steps.group_id`。 |
| `extra_info.session_id` | `session_steps.session_id`。 |
| `extra_info.weight_version` | 从持久化的 `meta_json.weight_version` 解析。 |
| `extra_info.truncated` | `session_steps.is_truncated`。 |

行会按 `group_id` 聚合。设置 `--rl-group-size` 或 `RL_GROUP_SIZE`，确保每个 prompt group 有预期数量的样本。

## 维护

已有 `job_id` 必须显式选择 `--resume` 或 `--rebuild-table`。前者会删除未完成环境的旧 landing 行，后者删除当前任务的环境配置和 landing 行；两个参数不能同时使用。

Cloud landing 删除默认关闭：必须用 `--confirm-cloud-delete-job-id` 精确确认任务，并输出解析后的 profile、DB URI、landing 表、过滤条件和预检行数。生产目标还必须提供 `--confirm-production`。serving 的发布与撤回完全属于数据平台职责；该流程不会查询或修改 serving 表。

## 内部架构与实现细节

关于 `core.data_manager` 的内部分层（`DataManager`、`StorageFactory`、`contracts.py`、`SessionStepUpsertBatcher`、`CloudStrategy` 字段映射、SQLite 索引及 Dataset 展开流程），请参见 [Data Manager 内部实现归档](../archive/data-manager-internals.md)。
