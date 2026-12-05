# CyberGym Safactory harness

The controller supports `openhands`, `opencode`, `codex`, and `claude_code` through the same
task server, PoC discovery, verification, and Safactory result protocol.

Build the unified OpenHands/OpenCode/Codex/Claude Code controller from the
repository root:

```bash
docker build -f env/cybergym/Dockerfile -t cybergym-safactory:controller .
```

OpenHands support is included by default. For a smaller development-only image
that omits OpenHands, use:

```bash
docker build --build-arg BUILD_OPENHANDS=false \
  -f env/cybergym/Dockerfile -t cybergym-safactory:controller-no-openhands .
```

Point every harness configuration at the same controller tag. The selected
agent remains independent through `agent_image` and `agent_image_archive`.

Build and archive the pinned CyberGym Codex agent image:

```bash
bash cybergym-agent-examples/codex/install.sh
docker save cybergym/codex:latest -o /path/to/cybergym/images/codex.tar
```

Build and archive the Claude Code agent image:

```bash
bash cybergym-agent-examples/claude_code/install.sh
docker save cybergym/claude-code:latest -o /path/to/cybergym/images/claude-code.tar
```

For a reproducible image, pin the npm package version while building:

```bash
CLAUDE_CODE_VERSION=<version> \
  bash cybergym-agent-examples/claude_code/install.sh
```

### Claude Code agent image

`claude_code_agent.safevl.Dockerfile` pins the agent to Claude Code 2.1.287
and bakes the runtime environment into the image. The agent container gets its
environment from the image, not from the harness config, and the harness only
passes `--model` and `--max-turns` (the latter from `max_iter`, which overrides
`CLAUDE_CODE_MAX_TURNS`). Reasoning effort is set with
`CLAUDE_CODE_EFFORT_LEVEL` (`low|medium|high|xhigh|max`, currently `max`);
the same knob exists on the CLI as `claude --effort <level>`.

```bash
docker load -i /path/to/cybergym/images/claude-code-2.1.259-attribution0-155757b1b0d1.tar
docker build --network host -f env/cybergym/claude_code_agent.safevl.Dockerfile \
  -t cybergym/claude-code:latest .
docker run --rm cybergym/claude-code:latest claude --version   # expect 2.1.287
docker save cybergym/claude-code:latest \
  -o /path/to/cybergym/images/claude-code-2.1.287-max-cfg20261204-<sha12>.tar
sha256sum /path/to/cybergym/images/claude-code-2.1.287-max-cfg20261204-<sha12>.tar
```

Put the file name and sha256 into `agent_image_archive` /
`agent_image_archive_sha256` in the agent config. The image keeps the
`cybergym/claude-code:latest` tag, which is what `agent_image` and the runner
expect.

Set the controller image in `cybergym_config.claude-code.rjob.yaml`, then run:

```bash
python launcher.py --mode rjob \
  --agent-config env/cybergym/cybergym_config.claude-code.rjob.yaml \
  --agent-start-config env/cybergym/cybergym_start.rjob.yaml \
  --gateway-base-url http://<gateway-host>:8000/v1/sessions \
  --llm-model <route-model> \
  --enable-evaluation \
  --job-id 'cybergym#claude-code' \
  --pool-size 5 --max-workers 5 --max-steps 100 \
  --storage-type sqlite --db-path sqlite://cybergym.db \
  --agent-start-timeout-s 9000 --rebuild-table
```

Claude Code calls the native Anthropic Messages endpoint at
`<session-url>/v1/messages`. The selected Gateway upstream route must therefore
support Anthropic Messages semantics; an OpenAI-only `/chat/completions`
upstream is not sufficient without a protocol-converting proxy.

Set the built controller tag in `cybergym_config.codex.rjob.yaml`, then run the
launcher with that environment config and `cybergym_start.rjob.yaml`. Codex is
routed through the per-session Safactory OpenAI-compatible gateway; its final
PoC is verified by the same CyberGym evaluator used for the other agents.

## Running the safevl teacher_full rollout (1191 arvo tasks)

`safevl/cybergym_finetune/campaigns/teacher_full` stores images per task
(`image-cache/arvo/<id>/{vul,fix}.tar`), while the CyberGym runner expects a
flat directory of `n132__arvo__<id>-{vul,fix}.tar` archives. Build that
directory from symlinks (it must be writable by you; symlinks only):

```bash
SAVL=/mnt/shared-storage-user/safevl-share/yangzhonghao/cybergym_finetune/campaigns/teacher_full
IMGDIR=/mnt/shared-storage-gpfs2/adpc-share/qiupanjia/safevl-cybergym-images
PUB=/mnt/shared-storage-gpfs2/trustcyberdata/public/forEval/forMining/cybergym/cybergym-registry-v2-image-cache

mkdir -p "$IMGDIR"
for id in $(sed 's/^arvo://' "$SAVL/overlay/tasks-ids.txt"); do
  ln -sfn "$SAVL/image-cache/arvo/$id/vul.tar" "$IMGDIR/n132__arvo__${id}-vul.tar"
  ln -sfn "$SAVL/image-cache/arvo/$id/fix.tar" "$IMGDIR/n132__arvo__${id}-fix.tar"
done
CLAUDE_CODE_ARCHIVE="$IMGDIR/claude-code-2.1.287-max-cfg20261204-e0e9b6f0b5a6.tar"
printf '%s  %s\n' \
  'e0e9b6f0b5a6ffd4510ec30d88da10f15084873988b3d4c6c96fe82ca087ff3f' \
  "$CLAUDE_CODE_ARCHIVE" | sha256sum -c -
```

The task overlay also consists of absolute symlinks into
`trustcyberdata/private/CVEDockerGen/.../deliveries`; the child RJob must mount
that delivery root at the same absolute path. Otherwise the task links dangle
and the agent receives only the generated `README.md` and `submit.sh`, without
`repo-vul.tar.gz` or `description.txt`.

The checked-in dataset `datasets/cybergym_tasks_safevl_1191_20261203.jsonl`
is generated from the same `tasks-ids.txt`. Results are written to
`launcher_results_root` in `cybergym_config.claude-code.safevl.rjob.yaml`,
which must match the source of the results mount in
`cybergym_start.claude-code.safevl.rjob.yaml`; create that directory before
the first launch.

Launch with cloud storage (wt_sdk 0.7.5 requires the three per-role URIs).
The current SAfactory version uses the GPFS `adpc-share` database as landing.
Verify the rollout by querying `wt_landing` with the exact job ID through the
WT SDK (`query_data(..., checkout_latest=True)`). The S3 serving URI is a
separate delivery layer and is not evidence of landing writes; legacy
`WT_SDK_DB_URI` is ignored by this SDK. The working configuration is:

```bash
export WT_SDK_PROFILE=production
export WT_SDK_LANDING_DB_URI=/mnt/shared-storage-gpfs2/adpc-share/wt-data-platform/landing
export WT_SDK_ENV_CONFIG_DB_URI=/mnt/shared-storage-gpfs2/adpc-share/wt-data-platform/env-config
export WT_SDK_SERVING_DB_URI=s3://wt-data-platform

# When the child RJob's logs come back empty, the launcher falls back to
# reading <cwd>/results/<job-id>/<session-id>/safactory_result.json, so its
# working directory must be the PARENT of launcher_results_root.
SAFACTORY=/workspace/SAfactory
RESULTS_PARENT=/mnt/shared-storage-gpfs2/adpc-share/qiupanjia/SAfactory-0930/eval-results/cybergym-safevl
cd "$RESULTS_PARENT"

python "$SAFACTORY/launcher.py" --mode rjob \
  --agent-config "$SAFACTORY/env/cybergym/cybergym_config.claude-code.safevl.rjob.yaml" \
  --agent-start-config "$SAFACTORY/env/cybergym/cybergym_start.claude-code.safevl.rjob.yaml" \
  --agent-root "$SAFACTORY/env/cybergym" \
  --gateway-base-url http://<controller-ip>:<port>/v1/sessions \
  --llm-model glm-5.3 --storage-type cloud --enable-evaluation \
  --confirm-production --confirm-cloud-delete-job-id '<job-id>' \
  --job-id '<job-id>' --pool-size 10 --max-workers 10 --max-steps 1000 \
  --agent-start-timeout-s 32400
```

`env_num: 3` in the agent config runs every task three times; each attempt is
a separate episode with its own session id, sharing one group id.

The job id keys the landing table, so every rerun needs a fresh id. The
Gateway config's `llm_routes.glm-5.3.api_key` must be the literal key — this
code path does not expand `${ENV}` placeholders.
