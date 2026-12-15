# SAfactory Harbor 环境

Harbor 环境通过 `runner.py` 在单次 episode 内启动 nested Docker、加载自描述任务 bundle、渲染 Harbor job 模板并执行 `harbor run`，最终由 `rule_evaluator.py` 将 verifier 产出的 `[0, 1]` reward 归一化为 SAfactory `0–10` 分数。

```text
一条 dataset row → 一个 SAfactory episode / Gateway session
  → 一个 RJob / Sandbox / Docker 运行实例（runner + dockerd + Harbor）
  → 一个 Harbor task / trial
  → SimulationStartResult → rule_evaluator → session 收尾
```

## 1. 快速开始（RJob / Sandbox / S3 Sandbox）

外层运行模式由启动配置里的环境变量 `SAFACTORY_DOCKER_MODE` 选择（缺省为 `rjob`）：

- **`rjob`**：runner 在 privileged RJob 内自启 nested dockerd（`fuse-overlayfs` + `/dev/fuse`），bundle 通过 GPFS 挂载提供。
- **`sandbox`**：一个 episode 对应一个 Sandbox 实例，runner 在 `/var/run/docker.sock` 上启动 dockerd（存储 driver 由 Sandbox 镜像决定），bundle 通过 Sandbox volume 挂载提供。
- **`s3 sandbox`（推荐）**：基于 `SAFACTORY_DOCKER_MODE: sandbox`，任务数据存于对象存储，由 launcher 生成预签名下载计划，Sandbox 内的 [input_bundle.py](input_bundle.py) 在运行时按需拉取到 `<bundle_root>/<task_id>/` 并自动解包 `payload.tar`（仅挂载 `bin`、`shared-images`、`results` 三个 AFS 目录）。
- **`docker`**：连接已在运行的 daemon（`DOCKER_HOST`，缺省 `/var/run/docker.sock`），runner 不启动也不停止它。

### 1.1 S3 Sandbox 模式（Claude Code / Codex / OpenCode）

S3 Sandbox 模式已提供开箱即用的三套标准配置与模板（所有示例内的相对路径 `./runner.py`、`./input_bundle.py`、`./templates/`、`./datasets/` 均按 `env/harbor/` 目录编写，使用前先复制到 `env/harbor/` 再按需修改）：

| Agent | Agent config 示例 | Start config 示例 | Harbor job 模板 |
| --- | --- | --- | --- |
| Claude Code | [harbor_claudecode_config.s3.sandbox.yaml](example/harbor_claudecode_config.s3.sandbox.yaml) | [harbor_claudecode_start.s3.sandbox.yaml](example/harbor_claudecode_start.s3.sandbox.yaml) | [harbor_claudecode_job.s3.sandbox.yaml](templates/harbor_claudecode_job.s3.sandbox.yaml) |
| Codex | [harbor_codex_config.s3.sandbox.yaml](example/harbor_codex_config.s3.sandbox.yaml) | [harbor_codex_start.s3.sandbox.yaml](example/harbor_codex_start.s3.sandbox.yaml) | [harbor_codex_job.s3.sandbox.yaml](templates/harbor_codex_job.s3.sandbox.yaml)（附 [templates/codex/models.json](templates/codex/models.json)） |
| OpenCode | [harbor_opencode_config.s3.sandbox.yaml](example/harbor_opencode_config.s3.sandbox.yaml) | [harbor_opencode_start.s3.sandbox.yaml](example/harbor_opencode_start.s3.sandbox.yaml) | [harbor_opencode_job.s3.sandbox.yaml](templates/harbor_opencode_job.s3.sandbox.yaml) |

关键约定：

1. **输入拉取（`input_bundle.py`）**：start config 通过 `sandbox.embedded_files` 将 `./input_bundle.py` 投递到固定路径 `/opt/safactory-harbor/input_bundle.py`。agent config 声明 `env_params.bundle_source: {type: s3, profile: <profile>}`，并固定设置 `bundle_root: /work/safactory/harbor-bundle`（`/work` 子目录）、`image_load_mode: task`、`shared_images_subdir: shared-images`。
2. **自定义 verifier 模块（`env_params.harbor_bin_on_pythonpath`）**：若任务交付在 `<bundle_root>/bin` 下提供自定义 verifier（如 `pass2fail_verifier:Pass2FailVerifier`），在 `env_params` 中设置 `harbor_bin_on_pythonpath: true`，runner 会只对 Harbor 进程注入 `PYTHONPATH=<bundle_root>/bin`（不要在 start config 的 `container.env` 中手写 `PYTHONPATH`）；使用 Harbor 内置 verifier 的数据集省略或设为 `false`。
3. **模板投递**：start config 的 `sandbox.embedded_files` 投递对应 job 模板到 `/opt/safactory-harbor/templates/`，并与 `env_params.harbor_template` 保持一致；Codex 还需一并投递 [templates/codex/models.json](templates/codex/models.json)。
4. **自动评测触发**：S3 Sandbox 示例均设置 `env_params.reward_source: runner`，自动触发 `rule_evaluator.py` 评分回写（详见 [Rule evaluator 评测指南](../../docs/guides/evaluation_CN.md)）。

### 1.2 RJob 模式与普通 Sandbox 模式

- **RJob 模式**：参考 [example/harbor_config.rjob.yaml](example/harbor_config.rjob.yaml)、[example/harbor_start.rjob.yaml](example/harbor_start.rjob.yaml) 与默认模板 [templates/harbor_template.yaml](templates/harbor_template.yaml)。启动配置需开启 `privileged: true` 并声明 `brainpp.cn/fuse=1`，并将 bundle 及所有 symlink 目标根以真实绝对路径挂入 RJob。
- **普通 Sandbox 模式**：参考 [example/harbor_config.sandbox.yaml](example/harbor_config.sandbox.yaml)、[example/harbor_start.sandbox.yaml](example/harbor_start.sandbox.yaml) 与 [templates/harbor_template.sandbox.yaml](templates/harbor_template.sandbox.yaml)。启动配置设置 `SAFACTORY_DOCKER_MODE: "sandbox"`，通过 `sandbox.embedded_files` 投递模板，并挂载 `/sandbox-data` 提供 bundle 与 agent binary。

> 使用 RJob / 普通 Sandbox 示例前，请确认 `env_params.harbor_template`、`SAFACTORY_HARBOR_TEMPLATE` 与 `embedded_files` 中引用的模板文件已对应到 `templates/` 下实际存在的模板（如 `templates/harbor_template.yaml` 或 `templates/harbor_template.sandbox.yaml`）。

## 2. 文件入口

| 文件 | 职责 |
| --- | --- |
| [runner.py](runner.py) | 解析 request、定位 bundle 任务、准备 nested Docker、委派镜像加载、渲染 job 模板并运行 Harbor、按证据定状态与 reward |
| [rule_evaluator.py](rule_evaluator.py) | 校验 Harbor 原生 reward 并归一化到 SAfactory 0–10，透传 `[GRADE]` 判分项 |
| [input_bundle.py](input_bundle.py) | S3 Sandbox 模式下的无凭据预签名下载脚本，按计划拉取任务文件到 `<bundle_root>/<task_id>/` 并解包 `payload.tar` |
| [templates/](templates/) | Harbor job 模板目录：声明 agent、model、`kwargs`、`env`、`mounts`、verifier 与超时倍数（静态部分） |
| [templates/harbor_template.yaml](templates/harbor_template.yaml) | 通用 Harbor job 模板（RJob / Docker 模式），也是未指定 `harbor_template` 时的默认模板 |
| [templates/harbor_template.sandbox.yaml](templates/harbor_template.sandbox.yaml) | 通用 Harbor job 模板（普通 Sandbox 模式，agent binary 从 `/sandbox-data` 挂载） |
| [templates/harbor_claudecode_job.s3.sandbox.yaml](templates/harbor_claudecode_job.s3.sandbox.yaml) | S3 Sandbox 模式 Claude Code 标准 job 模板 |
| [templates/harbor_codex_job.s3.sandbox.yaml](templates/harbor_codex_job.s3.sandbox.yaml) | S3 Sandbox 模式 Codex 标准 job 模板（配合 [templates/codex/models.json](templates/codex/models.json)） |
| [templates/harbor_opencode_job.s3.sandbox.yaml](templates/harbor_opencode_job.s3.sandbox.yaml) | S3 Sandbox 模式 OpenCode 标准 job 模板 |
| [example/](example/) | RJob、Sandbox 与 S3 Sandbox 运行配置示例（`*_config.*.yaml` / `*_start.*.yaml`），复制到 `env/harbor/` 后按需修改 |

## 3. 自描述 bundle 与任务定位

runner 把上游交付的 bundle 视为自描述目录，按约定定位单个任务：

```text
<bundle_root>/<task_id>/<profile_subdir>        ← Harbor `tasks[].path` 指向的 task 目录
<bundle_root>/bin/load_shared_images.py         ← legacy 模式必需，加载共享镜像归档
<bundle_root>/bin/load_image.py                 ← 两种模式都必需，加载本任务镜像
<bundle_root>/<shared_images_subdir>/           ← 共享镜像归档目录（legacy 模式及 S3 共享镜像归档）
```

- `task_id`、`profile_subdir`、`shared_images_subdir` 都必须是单个安全路径段（无分隔符、无 `.`/`..`、不以 `-` 开头）。task 目录本身可以是指向上游交付的 symlink。
- `bundle_root` 必须是已存在的绝对目录（不能是文件系统根），且 `bin/` 下存在 `image_load_mode` 所需的 loader（`legacy` 需要两个，`task` 只需 `load_image.py`）。
- task 目录必须包含 `task.toml`、`instruction.md`、`tests/test.sh` 和 `environment/` 目录，缺任一项 runner 在启动 Harbor 前失败。

镜像加载委派给 bundle 自带脚本（gzip 流式、`pre.tar`/`post.tar` 内层归档、overlay 深度 flatten 都由脚本处理）。runner 只把它们接到本 episode 的 dockerd（通过 `DOCKER_HOST`），并以隔离模式（`python -I`）运行，因为 bundle 是不可信数据：

| loader | runner 传入参数 | 运行于 |
| --- | --- | --- |
| `bin/load_shared_images.py` | `--runtime-dir <bundle_root>/<shared_images_subdir>` | 仅 `legacy` |
| `bin/load_image.py` | `--root <bundle_root> --task <task_id>` | `legacy`、`task` |

`image_load_mode` 选择调用哪些 loader：

- `legacy`（默认）：先加载整个共享镜像目录，再调用 `load_image.py`。旧 bundle 和现有配置不需要改动。
- `task`：只调用 `bin/load_image.py --task <task_id> --root <bundle_root>`，由该脚本负责本任务需要的全部镜像。S3 Sandbox 模式必须使用 `task`；合并后的 PJ 任务集合也使用该模式，避免加载整个共享镜像目录，也不传依赖 `sudo -n` 的 `--load-shared`。

## 4. Runner 参数（`env_params`）

| 参数 | 说明 |
| --- | --- |
| `bundle_root` | 自描述 bundle 的绝对路径（必填；S3 Sandbox 模式下须为 `/work` 的子目录） |
| `bundle_source` | 可选，S3 Sandbox 模式下由 launcher 消费，仅允许 `type: s3` 与 `profile` 两个键 |
| `dataset.task_id` | 本 episode 的任务身份，用于拼出 task 目录（必填，单个安全路径段） |
| `profile_subdir` | task 目录下的 profile 子目录，默认 `harbor-runtime-profile` |
| `shared_images_subdir` | 共享镜像归档子目录，默认 `_runtime`（部分 bundle 及 S3 Sandbox 模式须显式设为 `shared-images`） |
| `image_load_mode` | `legacy`（默认，两个 loader）或 `task`（只调用 `bin/load_image.py`），见 §3 |
| `harbor_bin_on_pythonpath` | 布尔值，默认 `false`。置 `true` 时 runner 仅向 Harbor 进程注入 `PYTHONPATH=<bundle_root>/bin`（要求 `bin` 目录解析后位于 `bundle_root` 内），供自定义 verifier 模块使用 |
| `runtime_env` | 透传给 Harbor 进程的公开环境变量；禁止覆盖模型凭据、`PATH`/`HOME`/`BASH_ENV`/`ENV`，以及 `DOCKER_`/`SAFACTORY_`/`LD_`/`PYTHON` 前缀；`HARBOR_*` 允许 |
| `harbor_template` | Harbor job 模板的绝对路径；缺省时按 `SAFACTORY_HARBOR_TEMPLATE` → `runner.py` 同级 `templates/harbor_template.yaml` → `/opt/safactory-harbor/templates/harbor_template.yaml` 查找 |
| `reward_source` | 设为 `runner` 时，即使未传 `--enable-evaluation`，SAfactory 也会自动触发 `rule_evaluator.py` 评分回写 |
| `reward_key` | verifier reward 字段名，默认 `reward` |
| `timeout_s` | runner 等待 `harbor run` 的时限，默认 900，必须为正 |

Agent 相关参数（`agent`、`agent_import_path`、`model`、`reasoning_effort`、`capture_http`、`agent_runtime`、`codex_config_dir`、`agent_env`、`agent_timeout_multiplier`）已从 `env_params` 移除，改由 job 模板声明。runner 仍收到这些键时会直接报错，而不是静默忽略。

## 5. Harbor 命令

Runner 只做两件事：渲染模板、执行 `-c`。

```bash
/opt/harbor-env/bin/harbor run \
  -c "$EPISODE_DIR/harbor/harbor-config.yaml" \
  --yes
```

- 模板见 [templates/](templates/)，只有三个会话相关的占位符会被替换：
  `{{task_path}}`、`{{job_name}}`、`{{gateway_url}}`。其余内容（agent、model、
  `kwargs`、`env`、`mounts`、超时倍数）全部静态写在模板里，因此新增透传项只需改
  模板，不需要改 Runner。
- 模板由启动配置投递到 `/opt/safactory-harbor/templates/`（RJob 用
  `rjob.embedded_files`，Sandbox 用 `sandbox.embedded_files`），并用
  `SAFACTORY_HARBOR_TEMPLATE` 指明模板的绝对路径。
- `jobs_dir` 在模板里写成相对路径 `harbor/jobs`：runner 把 Harbor 的 cwd 设为
  episode 目录，所以 job 仍然落在 `<episode>/harbor/jobs/`。
- `--yes` 只用于跳过 Harbor 的 host environment access 确认，与 `-c` 不冲突。
- **不能**再传 `--agent`：Harbor 一旦收到 `--agent` 会清空配置里的整个 `agents`
  列表（`harbor/cli/jobs.py` 中 `config["agents"] = []`），模板内容随之失效。
- `agents[].override_timeout_sec` 没有对应的 `harbor run` flag（只有 `trials` /
  `exec` 子命令有 `--agent-timeout`），这也是必须走配置的原因之一。

挂载约束（依据 Harbor 上游 `ServiceVolumeConfig` 与 adapter 安装逻辑）：

- `environment.mounts` 每项的 `read_only` 只能省略或为 `true`：schema 类型是
  `Literal[True]`，写 `false` 会校验失败。target 为文件的 bind 必须为 `true`，
  否则 Harbor 在 `compose up` 后对可写挂载执行 `mkdir -p`，破坏文件路径。
- `agents[].kwargs.version` 必须与挂载 binary 自报的版本（`claude --version` /
  `codex --version` 中的 `x.y.z`）完全一致。一致时 adapter 跳过安装；不一致时会
  联网安装 CLI，RJob 无公网时安装失败；安装成功的 `$HOME/.local/bin/claude` 还会因
  PATH 前置而遮蔽挂载的 `/usr/local/bin/claude`。版本号写成带引号的三段式字符串，
  例如 `"2.1.228"`。

Gateway 连接：模板的 `agents[].env` 里 `ANTHROPIC_BASE_URL` 由 `{{gateway_url}}`
渲染；`ANTHROPIC_API_KEY` 写成 `"${ANTHROPIC_API_KEY:-EMPTY}"`，由 Harbor 从进程环境
解析，默认 `EMPTY`。runner 同时把 `*_BASE_URL` / `*_API_KEY` 放进 Harbor 进程环境
（`model_connection_env`），前缀按模板声明的 agent 选择：`claude-code` 用
`ANTHROPIC_*`，`codex` / `opencode` 用 `OPENAI_*`，`openhands` 用 `LLM_*`。继承的
同名模型凭据会先被清除。Gateway URL 依次取
`SAFACTORY_GATEWAY_SESSION_URL_CONTAINER`、`SAFACTORY_GATEWAY_SESSION_URL`，再回退到
`gateway_base_url/session_id`。

## 6. Codex 配置目录

Codex 的基础 `config.toml` 及其附属文件（例如模型目录 JSON）在模板里声明：

```yaml
agents:
  - name: codex
    kwargs:
      config: /opt/safactory-codex-config/config.toml
```

模板同时需要把源目录只读挂到该 target：

```yaml
environment:
  mounts:
    - type: bind
      source: /abs/path/to/codex-config
      target: /opt/safactory-codex-config
      read_only: true
```

- Harbor 在宿主侧读取该 `config.toml`，合并本 session 的 `OPENAI_BASE_URL`，写入
  Task 内可写的 `CODEX_HOME`；源目录只读挂载，不作为 `CODEX_HOME`。
- `config.toml` 中引用附属文件时，使用 Task 内路径
  `/opt/safactory-codex-config/<file>`。
- `kwargs.config` 也可以直接写成内联对象（如 `model_catalog_json`、`model_context_window`），
  参考 [templates/harbor_codex_job.s3.sandbox.yaml](templates/harbor_codex_job.s3.sandbox.yaml)
  与 [templates/codex/models.json](templates/codex/models.json)，只挂载配置目录以提供模型目录 JSON。
- 该目录必须在运行实例内可见：RJob 通过 `mount_config` 挂载对应 GPFS 路径，S3 Sandbox 通过 `sandbox.embedded_files` 投递到 `/opt/safactory-harbor/codex-config/models.json`。

## 7. 运行环境前提

- `rjob` 模式的 nested dockerd 需要 root 和 `/dev/fuse`：start YAML 必须是 `privileged: true` 并声明
  `brainpp.cn/fuse=1`。runner 用 `--storage-driver=fuse-overlayfs --data-root=/docker-data`
  启动 dockerd，并把 daemon 报告的实际 driver 记入 `infra/preparation.json` 的
  `docker_driver`（只要求非空，不校验取值）。
- `sandbox` 模式需要 root，镜像内有 `docker`、`dockerd`；不要求 `/dev/fuse`，runner 不传
  storage driver 参数。
- bundle 及其 symlink 目标必须以真实绝对路径挂入 RJob，绝对 symlink 才能在 RJob 内解析；
  symlink-farm bundle 需把每个目标根都挂上（见 `*_start.rjob.yaml` 的 `mount_config`）。

## 8. 结果与状态判定摘要

每次 episode 产出：

- `SAFACTORY_RESULT_PATH`：`SimulationStartResult` JSON；stdout 同时打印 `SAFACTORY_RESULT_JSON <json>`。
- `<episode>/infra/`：`preparation.json`、`dockerd.log`、`image-load.log`。
- `<episode>/harbor/`：`harbor-config.yaml`（本次渲染的 job 配置）、`harbor-run.log` 和 Harbor job 目录（`jobs/<job-name>/`）。

`status` 只取三个值：

| status | 含义 | `total_reward` |
| --- | --- | --- |
| `succeeded` | 沙箱启动、agent 运行、verifier 判分、reward 写出四步全部正常完成；或 agent 因 API 错误中断但 verifier 写出了正分 | verifier reward（`[0, 1]`） |
| `truncated` | agent 已开始运行，之后被时限或轮次上限截断 | verifier reward（`[0, 1]`）；无有效 reward 时为 `null` |
| `failed` | 其他所有情况（含判分未产出有效 reward、agent 因 API 错误中断且没有正分） | `null` |

关键规则摘要：

- **不以进程退出码定状态**：有效 reward 由 runner 直接读取 `<trial>/verifier/reward.json`（优先）或 `reward.txt` 并校验 `mtime`（容差 2s）、格式与 `[0, 1]` 范围得出，缺失或无效时不以 0 分顶替。
- **truncated 入库分数**：`truncated` 会话有有效 reward 时保留 verifier 分数并标 `is_truncated=True`；无有效 reward 时由 SAfactory 写入 `-1`（`evaluator.eval_types.TRUNCATED_NO_REWARD_SCORE`），与判出的 `0` 分区分。
- **细粒度判分项 `[GRADE]`**：runner 解析 `<trial>/verifier/test-stdout.txt` 中的 `[GRADE]` 行写入 `metrics.grade`，经 `rule_evaluator.py` 透传至 `meta_json.eval.grade`。
- **完整内部规则归档**：R1–R12 判定顺序、异常时间戳与 `VERIFIER_EXCEPTION_TYPES` 兜底规则、Claude Code / Codex / OpenCode 结束原因解析，以及 `runner.py` 与 Harbor 容器内部执行流程均已归档至 [Harbor 状态判定与内部执行规则归档](../../docs/archive/harbor-status-rules.md)。
