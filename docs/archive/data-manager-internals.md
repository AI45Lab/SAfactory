# Data Manager Internals (Archive)

本文档归档 `core.data_manager` 的内部分层架构、策略契约、缓冲/批量更新机制与 SQLite/Cloud 后端实现细节。面向日常使用的精简说明请参见 [数据管理器（中文）](../guides/data-manager_CN.md) 或 [Data Manager (EN)](../guides/data-manager.md)。

---

## 模块分层与职责边界

`core/data_manager/` 保持精简的数据访问边界：Gateway 负责构造轨迹行并在 session close 时 drain/flush，Evaluator 负责行分类及最终奖励 upsert，Manager 负责未评测 session 的兜底完成逻辑，SQLite/Cloud strategy 只负责行持久化。

| 模块 | 职责 |
|------|------|
| `core/data_manager/manager.py` | 统一入口 `DataManager`，通过 `StorageFactory` 委托到具体存储策略，并可选启用 `SessionStepUpsertBatcher`。 |
| `core/data_manager/strategy_factory.py` | `StorageFactory` 延迟注册与实例化 `sqlite`（`SqliteStrategy`）和 `cloud`（`CloudStrategy`）。 |
| `core/data_manager/contracts.py` | 后端无关的数据契约：`SessionContext`（仅内存态，不落库）、`EnvironmentQuery`、`SessionStepQuery`。 |
| `core/data_manager/strategy/base_strategy.py` | 抽象基类 `StorageStrategy`，定义环境行与 session-step 行的 CRUD、查询和缓存清理接口。 |
| `core/data_manager/strategy/sqlite_strategy_impl.py` | SQLite 后端实现，包含表建模、运行时索引与后台批量写入。 |
| `core/data_manager/strategy/cloud_strategy_impl.py` | 基于 `wt-data-platform-sdk`（`wt_sdk`）的 Cloud/GPFS 后端实现。 |
| `core/data_manager/write_buffer.py` | 异步写入缓冲区，默认启用（可用 `--disable-buffer` 关闭）。 |
| `core/data_manager/upsert_batcher.py` | `SessionStepUpsertBatcher`，按 `upsert_batch_size` / `upsert_flush_interval` 合并 step 行更新。 |
| `core/data_manager/cloud_delete_guard.py` | `CloudDeleteGuard`，在 Cloud `--resume` / `--rebuild-table` 删除前执行 fail-closed 安全校验。 |
| `core/data_manager/load_yaml.py` & `yaml_aggregator.py` | 解析 agent config YAML、展开 dataset 行并注入内部元数据。 |

## 后端无关查询契约（`contracts.py`）

- `EnvironmentQuery`：支持按 `job_id`、`env_id`、`after_id`、`offset`、`limit`、`finished`、`is_deleted`、`group_id` 查询环境行。
- `SessionStepQuery`：支持按 `job_id`、`session_id` / `session_ids`、`record_id` / `record_ids`、`step_id`、`llm_model`、`after_id`、`limit`、`latest_first`、`is_terminal`、`is_trainable`、`checkout_latest`、`columns` 查询或定位待更新的轨迹行。
- `SessionContext`：仅用于内存工作流状态跟踪（`session_id`、`env_id`、`env_name`、`llm_model`、`group_id`、`job_id`、`total_reward`、`message_history`、`is_session_completed`），不直接作为数据行持久化。

## `CloudStrategy` 实现细节

1. **延迟加载与 Schema 校验**：仅在 `storage_type == "cloud"` 时导入 `wt_sdk`，并通过构造探测 `LandingRecord` 验证已安装版本包含 GPFS 路由与默认 `sub_job_id`（`wt-data-platform-sdk @ v0.8.2`）。
2. **三角色 URI 校验**：`init()` 要求 `WT_SDK_LANDING_DB_URI`、`WT_SDK_SERVING_DB_URI`、`WT_SDK_ENV_CONFIG_DB_URI` 全部非空，并默认设置 `AWS_EC2_METADATA_DISABLED=true`。
3. **字段映射**：
   - `record_id` <-> `id`
   - `llm_model` <-> `agent_model`
   - `request` 序列化在 `meta_json["request"]` 中；更新 `request` 时若未同时传入 `meta_json`，会先读取现有 `meta_json` 再合并写回。
   - `id`、`created_at`、`job_id`、`sub_job_id`、`source_updated_at`、`serving_updated_at` 在 Cloud 模式下禁止更新。
4. **进程内缓存**：`_env_configs`、`_record_job_ids`、`_record_session_ids` 用于减少重复查询与精确路由单行更新，可通过 `clear_environment_cache` / `clear_session_cache` 清理。
5. **训练拉取与图片处理**：`fetch_done_steps_with_context` 使用游标分页调用 `client.pull_data(dataset_type="RL", ...)` 过滤 `is_terminal = True AND is_session_completed = True`；`normalize_messages` 可通过 `S3Downloader` 将 `image_url` 转为 base64 data URI。

## SQLite 维护细节

SQLite strategy 会在运行时创建以下复合索引以加速调度和训练读取：

- `idx_job_environments_job_deleted_id` on `(job_id, is_deleted, id)`
- `idx_session_steps_job_trainable_id` on `(job_id, is_trainable, id)`

后台批量插入频率可通过环境变量调节：

- `AIEVOBOX_SQLITE_BULK_INSERT_BATCH_SIZE`：覆盖 SQLite 后台环境行插入 batch size。
- `AIEVOBOX_SQLITE_BULK_INSERT_PAUSE_S`：控制 SQLite 后台插入 batch 之间的暂停秒数。

## Dataset 展开流程（`core.data_manager.load_yaml`）

1. 读取 agent config 中的 `environments`。
2. 加载可选 `dataset` 文件（支持 JSON 数组、JSONL、YAML 列表、parquet；相对路径从 agent config 所在目录解析）。
3. 对每条 dataset row 复制 `env_params`，并将 `env_params.dataset` 设为该行数据。
4. 注入 config path、dataset path、dataset name 和 `dataset_load_mode` 等内部元数据。
5. 为每个 dataset item 创建 `env_num` 条 `job_environments` 记录，并生成确定性 `group_id`。
