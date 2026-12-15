# Sandbox Mode

Sandbox mode is a rollout runtime alongside Docker and RJob. Safactory creates Sandbox Instances directly through the DeepEnv OpenSandbox REST API, connects with the OpenSandbox SDK to run the agent entrypoint, and deletes each instance after rollout and optional evaluation. Instances are created from the agent config `env_image` with `extensions.project`; no Environment template (`environmentId`) is involved, and `environment_id`, `environmentId`, `required_mount_paths`, `creation_mode`, or `protected_execd` settings are rejected at config load.

## Prerequisites

1. The image from the agent config `env_image` must run execd on `sandbox.command_port` (`44772` by default). Safactory declares that TCP port in the direct REST API creation request because the pinned SDK (`opensandbox==0.1.9`) cannot pass `ports`. Starting execd in the image and declaring its platform port are both required for SDK commands and file access.
2. Safactory explicitly mounts the project AFS root at `/sandbox-data` and its `results` subdirectory at `/sandbox-data/results`, both with `readOnly: false`. Custom `sandbox.volumes` replace the default input mounts; Safactory preserves custom entries and adds the writable results mount if missing. Declaring any volume disables the platform's implicit project mount, so include every input mount the agent needs. Local Docker bind mounts are not translated; see `configs/config.sandbox.example.yaml` for the volume format.
3. The Sandbox must be able to reach `sandbox.gateway_base_url`, and the global `sandbox.network.allow` list must explicitly allow the Gateway host or IP.

Install dependencies and provide credentials:

```bash
pip install -r requirements.txt
export OPEN_SANDBOX_API_KEY='<ak>:<sk>'
export OPEN_SANDBOX_PROJECT='ailab-evobox'
```

## Configuration

Copy `configs/config.sandbox.example.yaml` and configure a cluster-reachable `gateway_base_url` together with `sandbox.network.allow`. The current control plane is `http://deepenv.sandbox.pjlab.org.cn`: set `domain` to the hostname without a scheme, path, or `/v1` (a full URL is also accepted), and set `protocol: http`. The runtime sends the credential from `api_key_env` (default `OPEN_SANDBOX_API_KEY`) via the `OPEN-SANDBOX-API-KEY` header and reads `project_env` (default `OPEN_SANDBOX_PROJECT`) when `project` is empty. The project must be your authorized short workspace name (for example `ailab-evobox`). Keep credentials in environment variables.

### Egress Network Policy (`sandbox.network`)

Sandbox mode enforces a default-deny egress policy (`defaultAction: deny`) globally across all instances created by `launcher.py --mode sandbox`:

```yaml
sandbox:
  network:
    allow:
      - "10.0.0.10"          # Gateway IP, CIDR, domain, or "*.example.com" (no URLs/ports)
    deny: []
```

- `sandbox.network.allow` is **mandatory**: missing or empty `allow` (or a `deny` rule that leaves no effective allowed egress or blocks the Gateway) raises `RuntimeConfigurationError`.
- `deny` only narrows `allow`. After instance creation, Safactory verifies `/v1/sandboxes/{sandbox_id}/network-policy` matches the submitted global policy and runs an in-container Python TCP connectivity probe to `gateway_base_url`.
- Agent start configs cannot override network policy; setting `network`, `network_policy`, or `networkPolicy` under an agent's `sandbox:` section fails config validation.

### Input Storage (`input_storage.s3_profiles`)

When Launcher-side S3 input preparation is needed (such as Harbor S3 bundles), configure `input_storage` at the **top level** of `--sandbox-config` (never nested inside `sandbox:`):

```yaml
input_storage:
  prepare_timeout_s: 900.0
  max_concurrent_preparations: 4
  s3_profiles:
    my_profile:
      endpoint_url: "https://YOUR_S3_ENDPOINT"
      bucket: "your-bucket"
      prefix: "path/prefix"
      region_name: "us-east-1"
      addressing_style: "path"
      access_key_id_env: "YOUR_S3_ACCESS_KEY_ID"
      secret_access_key_env: "YOUR_S3_SECRET_ACCESS_KEY"
      session_token_env: ""
      url_ttl_s: 1800
```

- `addressing_style` must be `path`, and `url_ttl_s` must be an integer between `1` and `604800`.
- Credential fields specify environment variable names only, and each credential env var within a profile must be distinct.

### Agent Overrides and Embedded Files (`sandbox.embedded_files`)

An agent can override resources, extensions, and volumes in its start config. For Docker-in-Sandbox workloads such as Harbor, set `extensions.runtimeClassName: sysbox-runc` in that agent's config and use an image containing Docker and its dependencies. FUSE is an additional capability enabled only when needed with `extensions.fuse: "true"`; extension values use strings. Geo3K uses the same runtime contract:

```yaml
agent_name: geo3k

container:
  workdir: /workspace
  runner_entrypoint:
    source: ./runner.py
    target: /work/safactory/runner.py
    command: "python /work/safactory/runner.py"

sandbox:
  volumes:
    - name: project-default-afs
      mountPath: /sandbox-data
      readOnly: false
  embedded_files:
    - source: ./helper.py
      target: /work/safactory/helper.py
```

- A local `runner_entrypoint.source` file is automatically added to `sandbox.embedded_files`, installed at `/work/safactory/instances/<sandbox-id>/<runner-filename>` during bootstrap, and substituted into the runner command.
- Global and per-agent `sandbox.embedded_files` lists are concatenated. Each entry requires `source` (relative paths resolve from the config file directory) and `target`, and is written via base64 during instance bootstrap.
- `container.mounts` remains Docker-only.

### Persistent Artifacts and Mounts

Results, runner logs, and Harbor trial artifacts use `/sandbox-data/results/<job-id>/<session-id>/`. `result_artifact_root` accepts this path or an empty value for the default; temporary or alternative roots are rejected. Results persist after instance deletion. A declared results mount must have `readOnly: false`; configuration normalization rejects a read-only results mount and does not duplicate an existing writable one.

Prepare the project's `results` directory so the target Sandbox can write through its actual UID mapping. `readOnly: false` enables a writable mount but does not bypass AFS permissions, especially for Sysbox. Allocation creates, writes, and removes a probe in the mounted results directory; failure stops allocation and never falls back to `/tmp`.

## Launch

Run the flow with:

```bash
python launcher.py \
  --mode sandbox \
  --sandbox-config configs/config.sandbox.example.yaml \
  --agent-config env/geo3k/geo3k_config.yaml \
  --agent-start-config env/geo3k/geo3k_start.yaml \
  --gateway-base-url http://YOUR_GATEWAY_HOST:8000/v1/sessions \
  --llm-model geo3k_model \
  --enable-evaluation \
  --job-id geo3k-sandbox-smoke \
  --pool-size 1 \
  --max-workers 1 \
  --max-steps 10
```

`--pool-size` controls the number of active instances. Workers start using ready leases while other instances are still being prepared, and the project quota must cover that concurrency. `create_timeout_s` bounds creation, waiting for running state, and connecting execd together. `bootstrap_timeout_s` bounds runner installation and the write probe (default 120 seconds), and `cancel_timeout_s` bounds command interruption (default 10 seconds). Refill uses `--container-refill-timeout-s`; a timeout cancels and cleans up allocation, returning its reserved row to the retry queue. Long rollout commands use `command_timeout_s`; cancellation interrupts their remote executions.

## Evaluation

Rule evaluation needs no Sandbox-specific settings. The rule evaluator receives the rollout result and the persisted trajectory after the Gateway session is closed.

## Lifecycle Limits

- DeepEnv Sandbox System does not implement pause, so Safactory never calls pause.
- Set `lifecycle_minutes` long enough to cover rollout, telemetry flush, and evaluation (must cover `command_timeout_s + 600` seconds).
- Use `cleanup_on_finish: false` only for debugging because it preserves quota-consuming instances.
