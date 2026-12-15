# Configuration

Safactory v2 uses several explicit configuration surfaces:

1. `gateway` config for model routes, telemetry, request logs, and storage.
2. `launcher.py` CLI flags for scheduling, storage, model route selection, evaluation, and runtime mode.
3. Agent config YAML passed with `--agent-config`, or all configs under `--agent-root`.
4. Agent start config YAML passed with `--agent-start-config`.
5. Optional global RJob config passed with `--rjob-config`.
6. Optional global Sandbox config passed with `--sandbox-config`.

`--mode` accepts `docker`, `rjob`, or `sandbox`. See [Sandbox mode](../internal/sandbox-mode.md) for the third runtime.

For a local SQLite run, gateway and launcher must share the same DB URI.

## Minimal Local Geo3K Run

Start gateway (see `configs/config.gateway.example.yaml` for the template):

```bash
python -m gateway --config configs/config.gateway.local.yaml
```

Run the standard Geo3K adapter:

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

For the first smoke test, use `env/geo3k/datasets/geo3k_sample.jsonl` in a local copy of `geo3k_config.yaml` if the default config points to a full parquet dataset that is not available on your machine.

## Essential CLI Flags

| Category | Flag | Default | Description |
|----------|------|---------|-------------|
| Job | `--job-id` | generated when empty | Identifier written to environment rows and trajectory rows. |
| Runtime | `--mode` | `docker` | Runtime allocator: `docker`, `rjob`, or `sandbox`. |
| Config | `--agent-config` | `None` | Path to one agent task YAML. |
| Config | `--agent-root` | `env` | Directory scanned for child YAML files when `--agent-config` is not set. Invalid YAMLs are skipped with warnings. |
| Config | `--agent-start-config` | `None` | YAML that defines how each agent runtime starts in Docker, RJob, or Sandbox. |
| Config | `--rjob-config` | `config.yaml` | Global RJob connection and auth config. |
| Config | `--sandbox-config` | `config.yaml` | Global OpenSandbox/Brainbox connection and policy config. |
| Storage | `--storage-type` | `sqlite` | `sqlite` or `cloud`. |
| Storage | `--db-path` | `sqlite://env_trajs.db` for SQLite | SQLite DB URI. Ignored in cloud mode, which uses `wt-data-platform-sdk` environment variables. |
| Gateway | `--gateway-base-url` | `http://127.0.0.1:8080/v1/sessions` | Gateway session root. Override this to match your gateway port. |
| LLM | `--llm-model` | `default` | Gateway route key used by agent rollouts. |
| LLM | `--llm-temperature` | `0.3` | Sampling temperature passed to agent runtimes. |
| Episode | `--max-steps` | `1000` | Maximum step budget passed to the runtime request. Gateway `max_steps` can enforce an additional request-level limit. |
| Pool | `--pool-size` | `1` | Base concurrency. Warm pool size is `ceil(pool_size * multiplier)`. |
| Pool | `--multiplier` | `1.2` | Warm-pool multiplier. |
| Pool | `--max-workers` | `0` | Worker count cap. `0` uses warm-pool size. |

## Common Operational & Advanced CLI Flags

Below are the most commonly adjusted recovery, Docker image, RL/evaluation, and circuit-breaker flags. The exhaustive CLI flag reference is archived in [Launcher Full CLI Reference](../archive/configuration-full-cli.md); you can also run `python launcher.py --help` for the live flag list:

| Category | Flag | Default | Description |
|----------|------|---------|-------------|
| Storage | `--resume` / `--rebuild-table` | `false` | Resume an existing `job_id` or delete and rebuild (mutually exclusive; Cloud deletion requires `--confirm-cloud-delete-job-id` and `--confirm-production` for production). |
| Storage | `--resume-clean-files-root` | `""` | Launcher-visible results root required by RJob resume cleanup; only `<root>/<job_id>/<session_id>` directories are removed. |
| Docker | `--docker-image-archive-dir` | `""` | Directory containing Docker image archives named `<repository>-<tag>.tar[.gz]`. |
| Docker | `--cleanup-docker-image` / `--no-cleanup-docker-image` | `false` | Remove images loaded from `--docker-image-archive-dir` after their containers finish. |
| Docker | `--cleanup-docker-container` / `--no-cleanup-docker-container` | `true` | Remove rollout containers after completion. |
| Evaluation | `--enable-evaluation` | `false` | Run evaluator flow after rollout. |
| RL / Eval | `--rl-group-size` / `--rl-epoch` | `0` / `1` | Override each YAML group's `env_num` / duplicate configs for multiple epochs. |
| RL / Eval | `--repeat-dataset-sequence` | `false` | Generate all rows of each dataset once per replica within each epoch. |
| RL / Eval | `--stop-after-success-score SCORE` | `None` | Cloud only. Mark the group's existing environment rows finished when a committed evaluation score reaches this threshold (0–10). |
| Circuit breaker | `--circuit-breaker` / `--no-circuit-breaker` | `true` | Stop scheduling when recent failures/timeouts exceed thresholds. Defaults: `--circuit-breaker-window 300`, `--circuit-breaker-min-samples 300`, `--circuit-breaker-failure-rate 0.99`, `--circuit-breaker-timeout-rate 0.5`, `--circuit-breaker-consecutive-timeouts 5`. |
| Logging | `--log-dir` / `--run-name` / `--console-log-level` | `logs` / `""` / `INFO` | Control run log directory and verbosity. |

## Gateway Config

See [Gateway](gateway.md) for full details. The fields most often changed are:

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

Agent config YAML defines task rows. Each row expands into one or more `job_environments` entries.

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

| Field | Required | Description |
|-------|----------|-------------|
| `env_name` | yes | Agent/runtime name. Must match `agent_name` in the start config. |
| `env_image` | no | Runtime image or image ID used by Docker/RJob allocation. |
| `env_num` | no | Number of parallel copies for each dataset row. Must be a positive integer. |
| `dataset` | no | Path to JSON, JSONL, YAML, or parquet data. Relative paths resolve from the config file directory. |
| `dataset_load_mode` | no | `eager` by default. `parquet_row_ref` stores lightweight row references for parquet files. |
| `dataset_columns` | no | Optional parquet column allowlist. With `parquet_row_ref`, only these columns are materialized for the runtime. |
| `env_params` | no | Public parameters passed to the runtime in `SimulationStartRequest.env_params`. |

For each dataset item, Safactory sets:

- `env_params.dataset` to the dataset row.
- internal metadata with config path, dataset path, dataset name, and load mode.
- a deterministic `group_id` based on `env_name` and task index.

## Agent Start Config YAML

Agent start config defines how to start the runtime for an `env_name`.

Single-agent form:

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

Multi-agent form:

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

Docker container fields:

| Field | Description |
|-------|-------------|
| `workdir` | Working directory for `docker exec`. |
| `runner_entrypoint` | Runner entrypoint for one episode. `source` is resolved relative to the start config file, mounted into Docker or embedded into RJob when local, and `command` is executed for each episode. |
| `idle_command` | Command used to keep an allocated container alive. |
| `run_command` | Legacy command field. Prefer `runner_entrypoint.command`. |
| `result_mode` | `json` by default. `exit_code` treats a zero exit code as success. |
| `network`, `platform` | Optional Docker runtime settings. |
| `env` | Environment variables injected into the container. |
| `mounts` / `volumes` | Docker bind mounts. Relative `source` paths resolve from current working directory. |
| `extra_args` | Additional `docker run` args. |
| `install_runner_script` | Boolean compatibility flag. Defaults to `false`. |

The runtime receives a `SimulationStartRequest` as stdin and through `SAFACTORY_START_REQUEST_JSON`. It must print a JSON object compatible with:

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

## RJob Config

Global RJob settings live in `config.yaml` or the file passed with `--rjob-config`:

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

Per-agent RJob settings live in `--agent-start-config` under `rjob:`:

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

When `container.runner_entrypoint.source` points to a local file, RJob mode embeds that file automatically. `starting_timeout_s` limits time in `Starting`, while `running_timeout_s` starts when the job reaches `Running`; either can be omitted to retain the legacy total timeout for that phase. Supported per-agent RJob keys include connection overrides, image pull policy, `resources`, `requests`, `env`, `labels`, `annotations`, `affinity`, `mount_config`, `mount`, `before_script`, `depends_on`, `embedded_files` for additional files, `replicas`, `poll_interval_s`, `starting_timeout_s`, `running_timeout_s`, `termination_grace_period_seconds`, `local_storage_in_mb`, and cleanup flags. `affinity.random_positive_tags` chooses one candidate tag independently for each submitted job; it does not inspect current node capacity.

## Useful Environment Variables

| Variable | Purpose |
|----------|---------|
| `AIEVOBOX_GATEWAY_CONFIG` | Optional path used by `launcher.py` to validate model route keys before startup. |
| `SAFACTORY_GATEWAY_LOG_PATH` | Gateway service log path. |
| `AIEVOBOX_SQLITE_BULK_INSERT_BATCH_SIZE` | Override SQLite background env-row insert batch size. |
| `AIEVOBOX_SQLITE_BULK_INSERT_PAUSE_S` | Pause between SQLite background insert batches. |

## Common Pitfalls

| Symptom | Fix |
|---------|-----|
| `unrecognized arguments: --env-config` | v2 uses `--agent-config`, not the old `--env-config`. |
| `unrecognized arguments: --llm-base-url` | Model endpoints live in gateway `llm_routes`; launcher uses `--llm-model` route keys. |
| Gateway and launcher start but evaluator sees no rows | Ensure gateway `storage_config.db_url` equals launcher `--db-path`. |
| Docker runtime cannot reach gateway on localhost | Add `--add-host=host.docker.internal:host-gateway` and use the helper-provided gateway session URL inside the runtime. |
