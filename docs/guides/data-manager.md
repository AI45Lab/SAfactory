# Data Manager

Safactory v2 records task environment rows and trajectory session rows through `core.data_manager`. The default local backend is SQLite (`sqlite://env_trajs.db`); `cloud` mode uses `wt-data-platform-sdk` with GPFS (`landing` / `env-config`) and S3 (`serving`) three-role URIs—see [Cloud (GPFS + S3) + LanceDB Storage](S3+LanceDB-storage.md).

For SQLite, keep these values identical:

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

## Storage Backends

| Backend | Use | Notes |
|---------|-----|-------|
| `sqlite` | Local development, smoke tests, single-machine evaluation. | Self-contained DB file. Gateway and launcher must share the same URI. |
| `cloud` | Cluster / RJob / Sandbox runs. | `--db-path` is ignored. Uses `wt-data-platform-sdk` with `WT_SDK_LANDING_DB_URI`, `WT_SDK_SERVING_DB_URI`, `WT_SDK_ENV_CONFIG_DB_URI`, and `WT_SDK_PROFILE` (`test` -> `landing_test` / `env_test`; `production` -> `wt_landing`). |

Buffered writes are enabled by default. Disable with `--disable-buffer` when debugging write ordering.

## Tables

### `job_environments`

One row per scheduled environment instance.

| Field | Meaning |
|-------|---------|
| `id` | Auto-increment primary key. |
| `job_id` | Launcher run identifier. |
| `env_id` | Session/environment UUID. This becomes `session_steps.session_id`. |
| `env_name` | Adapter name, for example `openclaw` or `openrt`. |
| `env_params` | Expanded public runtime parameters, including `dataset`. |
| `image` | Runtime image from `env_image`. |
| `group_id` | Deterministic group identifier used by RL grouping. |
| `finished` | Whether scheduling marked the row finished. |
| `is_deleted` | Soft-delete marker when YAML config changes. |
| `created_at` | Row creation timestamp. |

### `session_steps`

One row per gateway inference, direct trajectory step, or evaluation summary. Session close does not mutate data rows; after evaluation, `RewardCommitter` upserts the final reward and completion state into the last successful trajectory step.

| Field | Meaning |
|-------|---------|
| `id` | Auto-increment primary key. |
| `record_id` | Backend-neutral unique row identifier used for exact updates. |
| `session_id` | Session UUID. Matches `job_environments.env_id`. |
| `step_id` | Step index inside the session. Gateway telemetry uses request sequence IDs. |
| `env_name` | Adapter name. Gateway may patch it after resolving the environment row. |
| `llm_model` | Gateway route key or model name associated with the row. |
| `group_id` | RL group identifier. |
| `job_id` | Launcher run identifier. |
| `messages` | JSON-serialized request-side conversation history. |
| `request` | Original or normalized provider request for the current step. |
| `response` | Raw or normalized assistant response/action for the current step. |
| `step_reward` | Per-row reward. Evaluation commit writes final score here. |
| `reward` | Cumulative reward. Evaluation commit also writes final score here. |
| `meta_json` | Unified JSON metadata. Contains `event_type` for gateway/evaluation events. |
| `is_terminal` | Whether this row terminates the session. |
| `is_truncated` | Whether termination was caused by truncation. |
| `is_session_completed` | Whether the session is sealed for readers/evaluators. |
| `is_trainable` | Whether RL Buffer Server should read this row. |
| `created_at` | Row creation timestamp. |

## Row Types

The row type is usually determined by `meta_json.event_type` and `is_trainable`.

| Type | Marker | Trainable | Produced by |
|------|--------|-----------|-------------|
| Gateway inference | `event_type = gateway_inference` | Usually `false`; may be marked trainable by reward commit when it is a valid trajectory row. | `gateway.storage` telemetry. |
| Evaluation summary | `event_type = evaluation_summary` | `false` | `RewardCommitter` when no trainable row exists. |
| Runtime/direct step | no special event type | `true` when recorded as trainable | Custom runtimes or data manager callers. |

The evaluator and RL Buffer Server intentionally ignore non-trainable event rows.

## Query Examples

List recent environment rows:

```bash
sqlite3 env_trajs.db "
  SELECT id, job_id, env_id, env_name, group_id, finished, created_at
  FROM job_environments
  ORDER BY id DESC
  LIMIT 20;"
```

List recent session rows:

```bash
sqlite3 env_trajs.db "
  SELECT id, session_id, step_id, env_name, llm_model, step_reward, reward,
         is_terminal, is_session_completed, is_trainable, created_at
  FROM session_steps
  ORDER BY id DESC
  LIMIT 20;"
```

Inspect gateway event types:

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

Inspect one session:

```bash
sqlite3 env_trajs.db "
  SELECT id, step_id, step_reward, reward, is_terminal,
         is_session_completed, is_trainable, created_at
  FROM session_steps
  WHERE session_id = '<session-id>'
  ORDER BY step_id, id;"
```

Find rows consumed by the RL Buffer Server:

```bash
sqlite3 env_trajs.db "
  SELECT id, session_id, step_id, env_name, group_id, step_reward, is_truncated
  FROM session_steps
  WHERE job_id = '<job-id>' AND is_trainable = 1
  ORDER BY id
  LIMIT 50;"
```

Summarize final scores:

```bash
sqlite3 env_trajs.db "
  SELECT env_name, COUNT(*) AS completed_rows, AVG(step_reward) AS avg_score
  FROM session_steps
  WHERE is_session_completed = 1 AND is_trainable = 1
  GROUP BY env_name;"
```

## Training Data Use

`rl/buffer_server.py` reads completed rows through `fetch_done_steps_with_context`:

| Buffer field | Source |
|--------------|--------|
| `messages` | `session_steps.messages` plus assistant `response`. |
| `reward` | `session_steps.step_reward`. |
| `instance_id` | `session_steps.group_id`. |
| `extra_info.session_id` | `session_steps.session_id`. |
| `extra_info.weight_version` | Parsed from persisted `meta_json.weight_version`. |
| `extra_info.truncated` | `session_steps.is_truncated`. |

Rows are grouped by `group_id`. Set `--rl-group-size` or `RL_GROUP_SIZE` so each prompt group has the expected number of samples.

## Maintenance

An existing `job_id` requires either `--resume` or `--rebuild-table`. Resume deletes stale landing rows for unfinished environments; rebuild deletes the current job's environment and landing rows. The options are mutually exclusive.

Cloud landing deletion is fail-closed: it requires an exact `--confirm-cloud-delete-job-id` and logs the resolved profile, DB URI, landing table, filter, and preflight row count. Production additionally requires `--confirm-production`. Serving publication and withdrawal remain entirely outside Safactory; this flow never queries or mutates a serving table.

## Internals & Architecture

For deep `core.data_manager` layering (`DataManager`, `StorageFactory`, `contracts.py`, `SessionStepUpsertBatcher`, `CloudStrategy` schema mapping, SQLite runtime indexes, and dataset expansion internals), see [Data Manager Internals Archive](../archive/data-manager-internals.md).
