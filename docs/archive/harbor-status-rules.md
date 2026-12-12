# Harbor 状态判定与内部执行规则归档

本文档归档 `env/harbor/runner.py` 的深层内部规则，包括 R1–R12 状态判定表、reward 文件五项校验与 mtime 容差、异常时间戳与类型兜底规则、Agent 结束原因解析细节、`[GRADE]` 细粒度判分解析，以及 `runner.py` 与 Harbor 镜像内部执行链路。

日常接入与快速上手请返回 [env/harbor/README.md](../../env/harbor/README.md)。

---

## 1. 状态与 reward 判定规则（R1–R12）

`status` 只取三个值，含义固定：

| status | 含义 | `total_reward` |
| --- | --- | --- |
| `succeeded` | 沙箱启动、agent 运行、verifier 判分、reward 写出四步全部正常完成；或 agent 因 API 错误中断但 verifier 写出了正分（R10a） | verifier reward（`[0, 1]`） |
| `truncated` | agent 已开始运行，之后被时限或轮次上限截断 | verifier reward（`[0, 1]`）；无有效 reward 时为 `null` |
| `failed` | 其他所有情况（含判分未产出有效 reward、agent 因 API 错误中断且没有正分） | `null` |

### 1.1 核心原则与 reward 文件五项校验

- **任何一层的返回码都不是状态依据**：`harbor run` 对 trial 失败恒返回 0，`tests/test.sh` 的退出码 Harbor 不读取，`runner.py` 进程恒返回 0。
- **有效 reward 由 runner 直接读文件判断**，不只看 trial 的 `verifier_result`：
  1. `verifier.started_at` 非空；
  2. `<trial>/verifier/reward.json`（优先）或 `reward.txt` 存在；
  3. 文件 `mtime` 不早于 `verifier.started_at`（容差 `2s`，即 `REWARD_MTIME_TOLERANCE_S`，排除 shared 模式下 agent 预先写入的旧文件）；
  4. 内容按 Harbor 0.25 规则可解析，且包含配置的 `reward_key`（默认 `reward`）；
  5. 数值在 `[0, 1]` 内且为有限浮点数。
  任一不满足即 `harbor_reward=null`，按判定表落到 `termination=verifier_failed`、`failure_stage=verifier`（已判为 `truncated` 的会话保持 `truncated`，`total_reward=null`）。**不写 0 分顶替。**
- **Harbor 0.25 解析规则**：`reward.json` 必须是 JSON 对象且所有值为有限数；`reward.txt` 只能是一个有限浮点数且固定只提供 `reward` 键（配了自定义 `reward_key` 的任务不能用 txt 交分）。空文件、非 UTF-8、标量 JSON 都按 `verifier_failed` 记，不会冒成 `prepare_failed`。
- `0` 分只表示「agent 做了但没做对」；判分无法完成记 `failed`。

### 1.2 R1–R12 判定顺序（命中第一条即停）

| 序号 | 条件 | status | termination | failure_stage |
| --- | --- | --- | --- | --- |
| R1 | runner 准备阶段异常 | failed | `prepare_failed` | `prepare` |
| R2 | runner 时限触发，agent 已开始 | truncated | `runner_timeout` | — |
| R3 | runner 时限触发，agent 未开始 | failed | `runner_timeout` | 停留的阶段 |
| R4 | 无 trial 目录或无 trial result | failed | `harbor_error` | `harbor_start` |
| R5 | `environment_setup` 未结束或 `agent_setup` 未开始 | failed | `env_failed` | `environment` |
| R6 | `agent_setup` 未结束或 agent 未开始 | failed | `agent_setup_failed` | `agent_setup` |
| R6b | 无有效 reward，agent 未被截断（非 `max_turns`、非 `AgentTimeoutError`），且异常阶段为 verifier 或 verifier 已开始但未结束 | failed | `verifier_failed` | `verifier` |
| R7 | agent 结束记录为 `completed` | 进 R11 | — | — |
| R8 | `max_turns` | truncated | `max_turns` | — |
| R9 | `exception_type=AgentTimeoutError` | truncated | `agent_timeout` | — |
| R10a | agent 结束原因是 `api_error`，有效 reward 大于 0 | succeeded | `api_error` | — |
| R10a | agent 结束原因是 `api_error`，reward 为 0、缺失或无效 | failed | `api_error` | `agent` |
| R10b | agent 日志无结论，且没有异常记录或异常阶段为 verifier（此时 reward 必然有效） | 进 R11 | — | — |
| R10c | 其余情况（异常阶段为 agent） | failed | `agent_error` | `agent` |
| R11 | reward 有效 | succeeded | `completed` | — |
| R12 | 其余 | failed | `verifier_failed` | `verifier` |

### 1.3 优先级与异常时间戳兜底规则

- **有效 reward 文件一律采用**：沙箱约定 verifier 未跑完不写 reward 文件，所以文件有效即表示判分已完成，verifier 之后抛出的异常只记入 `harbor_warnings`。
- **截断优先于 verifier 失败**：agent 已到轮次或时限上限（R8/R9）时，verifier 失败不把状态改成 `failed`，仍记 `truncated`、`total_reward=null`，原因写入 `harbor_warnings`（`truncated without a valid reward: ...`）。
- **truncated 的入库分数**：有 reward 时写 verifier 分数并标 `is_truncated=True`；没有 reward 时写 `-1`（`evaluator.eval_types.TRUNCATED_NO_REWARD_SCORE`）并标 `is_truncated=True`，与判出的 0 分区分。外层超时（`timeout_layer` 为 `docker_exec`、`sandbox_command`、`rjob_wait_terminal`）且没有 reward 时记 `failed`，不写分数。
- **R7 先于 R9**：agent 已正常结束、只是进程晚于时限退出，按 `succeeded` 处理，`AgentTimeoutError` 记入 `harbor_warnings`。
- **异常阶段按时间判定与类型清单兜底**（`_exception_phase`）：
  - `exception_info.occurred_at` 不早于 `verifier.started_at` 记为 `verifier` 阶段，早于则记为 `agent` 阶段。Harbor 只保留第一个异常，所以这也是流程中最早出错的阶段。
  - 两个时间任一缺失或无法解析时，回退到 `VERIFIER_EXCEPTION_TYPES` 类型清单（`VerifierTimeoutError`、`VerifierOutputParseError`、`RewardFileNotFoundError`、`RewardFileEmptyError`、`AddTestsDirError`、`DownloadVerifierDirError`）：在清单内按 `verifier`，否则按 `agent`。有无解析器的 agent 走同一条规则。
- **truncated 会话保留有效的 verifier reward**：`total_reward` 取 reward 文件的值，下游以 `truncated` 字段区分；`rule_evaluator.py` 对 `succeeded` 和 `truncated` 都计分。
- **API 中断但有正分时记分**（R10a）：verifier 写出大于 0 的有效 reward，说明任务在中断前已完成，记 `succeeded` 并保留分数，`termination` 仍为 `api_error` 供统计区分；0 分不能说明模型能力，仍记 `failed`、不记分。
- **API 错误只在未截断时生效**（R8/R9 先于 R10a）。运行中报错但重试后正常完成的任务由 R7 先命中，尾部重试痕迹只记 `agent_exit.retrying_at_end` 供统计。
- `harbor_fatal_errors` **非空当且仅当 `status=failed`**（`rule_evaluator.py` 以它为空作为计分前提）；`succeeded` / `truncated` 中的 Harbor 异常进 `harbor_warnings`。

---

## 2. Agent 结束原因解析规则

`<trial>/agent/claude-code.txt`（或 `codex.txt`、`opencode.txt`）是 stream-json 全量输出，长任务可达数十 MB，因此只读末尾 64 KiB 内的最后 20 个非空行：

- **claude-code**：窗口内最后一条 `type=result` 记录。以 `terminal_reason` 为准（`completed` / `max_turns` / `api_error` / `other:<值>`），`subtype=error_max_turns` 作后备；记录没有 `terminal_reason` 字段时（旧版 Claude Code），`subtype=success` 且 `is_error` 非 true 视为 `completed`，其余记 `other:<subtype>`。API 错误时 `subtype` 仍是 `success`，只看它必然误判。错误文本同时查 `result` 字段与 `message.model="<synthetic>"` 的 assistant 记录，按 `API Error:` 归类为 `model_unavailable` / `connection` / `rate_limit` / `session_closed` / `quota` / `server_error` / `other`，仅用于统计。
- **codex**：`turn.completed` → `completed`；`turn.failed` → `api_error`；`error` 记录中 `message` 以 `Reconnecting... <n>/<max>` 开头的只是重连通知（codex 随后退避重发请求，不结束 turn），不计为 `api_error`，之后出现任何其他记录即视为已恢复；其余 `error` → `api_error`（如 `exceeded retry limit, last status: 429` 归为 `rate_limit`）。窗口最后一条记录是重连通知时置 `retrying_at_end`，只用于统计。
- **opencode**：`opencode run --format=json` 的事件流，按顺序回放窗口内的事件，最后一个给出结论的事件生效。`step_finish` 的 `part.reason=stop` → `completed`；其他取值记 `other:<值>`（`tool-calls` 表示这一轮以工具调用结束、后面还有下一轮，不是终态）；`step_start` 之后没有 `step_finish` 记 `unknown`；`error` 事件（此前没有以 `stop` 结束）→ `api_error`，错误文本取 `error.data.message`，`statusCode` 记入 `api_error_status`。`error` 事件可能带回整个请求体（如 base64 图片）而单行超过 64 KiB，此时窗口内没有完整行，只读最后一行的开头 8 KiB：能识别事件类型（`{"type":"error"`），但 `message` 的闭合引号与 `statusCode` 通常在读取范围之外，`api_error_text` / `api_error_kind` / `api_error_status` 可能为空；这只影响统计细分，`reason=api_error` 的判定与状态不变。
- **无解析器的 agent**：记 `reason=unknown, parser=null`，日志存在时仍填 `source`，作为 agent 阶段已开始的证据（R2/R3）；状态按 R10b/R10c 由异常阶段决定。解析器内部任何异常都捕获为 `unknown` 并记入 `harbor_warnings`，不影响 episode 正常写出。
- **与 `exception_type` 的关系**：解析器给出结论（`completed`、`max_turns`、`api_error`）时，`exception_type` 只记录，不参与判定（例外是 R9 的 `AgentTimeoutError`，它来自 Harbor 自己的计时）。

---

## 3. 细粒度判分项 `[GRADE]` 与指标字段

任务侧按沙箱规范逐项打印 `[GRADE] check=... status=... score=... msg=...` 与 `[GRADE] summary reward=...`。runner 解析 `<trial>/verifier/test-stdout.txt`，写入 `metrics.grade = {checks: [{check,status,score,msg}], summary, errors, source}`；没有 `[GRADE]` 行时为 `null`。`rule_evaluator.py` 把它放进 `EvalResult.artifacts.grade`，`evaluator/reward_committer.py` 再写成 `meta_json.eval.grade`（与 `eval.status`、`normalized_score_10`、`result` 同级）。

`metrics` 还带 `termination`、`failure_stage`、`agent_exit`、`harbor_exception`、`stage_timing`、`evidence{trial_result,agent_log,verifier_stdout,reward_file}`，便于从结果库回查文件。

- 超时处理：向 Harbor 发 `SIGTERM`，最多等待 30s 让取消写入稳定；agent 已开始时结果标记 `truncated`（R2），否则为 `failed`（R3）。

---

## 4. `runner.py` 内部执行流程

runner 以 `/opt/harbor-env/bin/python runner.py` 在 RJob 容器（Sandbox 模式为 Sandbox 实例）内作为 episode 入口运行，`main()` 按固定顺序把一条请求跑成一个 `SimulationStartResult`：

1. **注册信号处理** —— 给 `SIGTERM`/`SIGINT` 装 handler；收到即 `nested.cleanup()` 停掉 Harbor 与 dockerd 进程组后退出，保证被 launcher 取消时不留孤儿 daemon。
2. **读取请求** —— `read_request()` 从 `SAFACTORY_START_REQUEST_JSON` 解析 JSON；先单独取出 `session_id` 和 `env_params.dataset.task_id`，使后续 resolve 阶段的失败也能带上身份信息。
3. **解析 RunSpec** —— `resolve_run_spec()` 把 `env_params` 规整成一个 `RunSpec`：`resolve_task_record()` 按约定定位 task 目录，解析 Gateway URL、`harbor_template`、`runtime_env`、`harbor_bin_on_pythonpath`、`reward_key`、`timeout_s`，并算出 episode 目录、Harbor `jobs` 根和 job 名。请求里若还带着已迁移到模板的 agent 参数，直接报错。
4. **校验 task** —— 建 `episode_dir`，`validate_task_record()` 检查 task 目录存在且含 `task.toml`、`instruction.md`、`tests/test.sh` 和 `environment/`，缺任一项即失败，不启动 dockerd。
5. **起 nested dockerd** —— `nested.start()` 按 `SAFACTORY_DOCKER_MODE` 分支：`rjob` 模式要求 root 和 `/dev/fuse`，以 `--storage-driver=fuse-overlayfs --data-root=/docker-data` 启动 dockerd；`sandbox` 模式要求 root，只传 `--host`；`docker` 模式不启动 dockerd。随后最多等待 120s（每轮失败后 `sleep 1s`）等 daemon 就绪：依次执行 `docker version`（超时 5s，daemon 不可达时返回非零，作为就绪判据）、`docker info --format '{{.Driver}}'`（超时 5s，driver 须非空）和 `docker compose version`（超时 20s）。daemon 连接只通过显式的 Unix `DOCKER_HOST` 暴露给后续步骤。
6. **加载镜像** —— `load_task_images()` 以隔离模式（`python -I`）运行 bundle 自带的 loader（`legacy`：`bin/load_shared_images.py` 和 `bin/load_image.py`；`task`：只运行 `bin/load_image.py`），经 `DOCKER_HOST` 接到本 episode 的 daemon；每个 loader 超时 `1800s`，输出写 `infra/image-load.log`。runner 不解析归档格式，镜像加载由 bundle 脚本负责。
7. **写准备回执** —— `infra/preparation.json` 记 `status=prepared` 及 task 身份、路径，作为“已进入 Harbor 前”的落点。
8. **运行 Harbor** —— `run_harbor()` 先 `render_job_template()` 把模板渲染成 `<episode>/harbor/harbor-config.yaml`，再用 `rendered_template_agent()` 回读 `agents[0].name` 决定凭据前缀；随后用 daemon env 叠加 `model_connection_env()`（`*_BASE_URL`=Gateway、`*_API_KEY=EMPTY`）和 `runtime_env`（若 `harbor_bin_on_pythonpath=true`，则额外设置 `PYTHONPATH=<bundle_root>/bin`），`Popen` 执行 `harbor_command(config_path)`，`wait(timeout_s)`。超时则对进程组发 `SIGTERM`，返回码记 `124` 并标记 `timed_out`。Harbor 日志写 `harbor/harbor-run.log`。
9. **取消收尾（仅超时）** —— `wait_for_cancellation_cleanup()` 最多轮询 `30s`，等 `result.json`、trajectory 和 `manifest.json` 的大小/mtime 连续两次不变，确保 Harbor 的异步取消写入稳定后再解析。
10. **解析结果** —— `parse_harbor_result()` 按 §1.2 的 R1–R12 判定表定 `status`：trial 目录按目录发现（超时被杀时 `result.json` 可能没落盘），agent 结束原因由 §2 的解析器从尾部窗口得出，reward 由 §1.1 的五项检查从 reward 文件本身得出，`[GRADE]` 由 §3 从 `test-stdout.txt` 解析。`total_reward` 在 `succeeded` 和 `truncated` 且 reward 有效时有值，`failed` 恒为 `null`。
11. **异常兜底与清理** —— 任一步抛异常走 `_failure()`（`termination=prepare_failed`、`total_reward=null`），带上已知 `task_id` 和 `timed_out`；`finally` 里 `nested.cleanup()` 停 Harbor 与 dockerd。
12. **落盘与打印** —— 把结果写到 `SAFACTORY_RESULT_PATH`（原子替换），并在 stdout 打印 `SAFACTORY_RESULT_JSON <json>` 供 launcher 回退解析。`main()` 恒返回 0，成败由结果 JSON 的 `status` 表达。

---

## 5. Harbor 镜像内部执行流程与 Trial 目录布局

runner 调用的 `harbor run` 在同一个运行时镜像内执行（含 `/opt/harbor-env` 下的 Harbor CLI 与 Python）。Harbor 把模板 `tasks[].path` 指向的 task 跑成**一个 trial**，阶段划分与各阶段起止时间可在 trial `result.json` 中看到（`environment_setup` / `agent_setup` / `agent_execution` / `verifier`），各阶段预算由 task 自身 `task.toml` 与 job 模板的超时覆盖共同决定：

1. **读取 task** —— 解析 `task.toml`：`[environment]` 的 `docker_image` 与 `build_timeout_sec`、`[agent].timeout_sec`、`[verifier]` 的 `topology` / `environment_mode` / `timeout_sec`，以及 task 目录内的 `docker-compose.yaml`、`instruction.md`、`tests/test.sh`、`environment/`。
2. **environment_setup** —— 以模板的 `environment.type: docker` 在 nested daemon 上拉起 Compose 服务、网络与容器，挂载 task 工作目录。镜像引用的 tag 必须已由 runner 调用的 bundle loader 加载进 daemon，Harbor 自身不加载归档；`environment_mode=shared` 表示 Agent 与 verifier 共用同一套环境容器。
3. **agent_setup** —— 把 Agent runtime 以只读 bind 挂进 Agent 容器（模板的 `environment.mounts`，如 claude-code 的 binary 挂到 `/usr/local/bin/claude`），注入模板 `agents[].env` 声明的环境变量，并准备 Agent 自身的配置目录（例如 `CLAUDE_CONFIG_DIR`、codex 的 `CODEX_HOME`）。
4. **agent_execution** —— 在 Agent 容器内启动 Agent 适配器（claude-code 形如 `claude --output-format=stream-json --print …`），模型请求经 `*_BASE_URL` 指向的 Gateway 转发；Agent 在环境容器里按 `instruction.md` 执行任务。过程写 `agent/claude-code.txt`、`agent/trajectory.json`、`agent/sessions`。
5. **verifier** —— 运行 task 的 `tests/test.sh`（或自定义 `verifier.import_path`），产出 `verifier_result.rewards`（落 `verifier/reward.json` 或 `verifier/reward.txt`、`verifier/test-stdout.txt`）；`environment_mode` 决定校验是复用 shared 环境还是起 isolated 容器。runner 直接读此处的 reward 文件并取 `reward_key` 对应的值，不依赖 `verifier_result`。
6. **汇总产物** —— Harbor 写 job 级 `result.json`（`stats`、`evals`、`reward_stats`）、trial 级 `result.json`（含各阶段起止、`agent_result` 的 token/cost、`verifier_result`）、`artifacts/manifest.json` 及各容器日志，供 runner 回读。

单个 trial 目录（`harbor/jobs/<job-name>/<trial-name>/`）布局：

| 路径 | 内容 |
| --- | --- |
| `result.json` / `config.json` / `lock.json` | trial 结果、展开后的运行配置、并发锁 |
| `trial.log` | Harbor 对本 trial 的编排日志 |
| `agent/` | `claude-code.txt` / `codex.txt` / `opencode.txt`、`trajectory.json`、`sessions/`、`setup/` 等 Agent 产物 |
| `verifier/` | `reward.json` / `reward.txt`、`test-stdout.txt` 等 verifier 产物 |
| `artifacts/` | `manifest.json` 与收集到的容器 `logs/` |

Harbor 只按 task 定义创建环境、Agent 与 verifier 并产出 reward；它不从 dataset 推导 task、不猜错误镜像名、也不补全缺失归档——这些在进入 `harbor run` 前已由 runner 和 bundle loader 处理完毕。
