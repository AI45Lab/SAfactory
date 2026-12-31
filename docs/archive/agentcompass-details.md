# AgentCompass 实现细节、部署机制与历史验收归档

本文档归档自 [AgentCompass README](../../env/agentcompass/README.md)，完整保留结果契约细节、镜像依赖说明、原生 LLM judge 路由约束、`prepare_shared_data.py` 内部部署机制、历史文档差异、公共层已知限制以及验收记录。日常使用与快速上手请回到 [AgentCompass README](../../env/agentcompass/README.md)，28 个 benchmark 的数据与运行就绪状态见 [共享数据准备状态](../../env/agentcompass/DATA_READINESS.md)。

## 结果契约细节、结果挂载与 WT 共享层约束

以下为 [AgentCompass README](../../env/agentcompass/README.md) 中“已验证结果契约”表的补充细则：

- 除已验证的 13 个 benchmark 外，其余 15 个 benchmark 尚无结果转换，runner 对其 fail closed。
- 所有 detail 必须包含固定 revision 的顶层 `task_id` 和恰好一个 attempt。只有 `completed`、空 `error` 且 benchmark-specific 字段一致的结果才能评分。未知 ID、alias、schema、冲突字段和 `run_error`/`eval_error`/`skipped` 均 fail closed。runner 只会保留源码明确提供且不改变语义的字段，不会从 `correct`、grade、label 或 summary 推导 verdict/reason，也不会过滤正常答案文本。
- AgentCompass 原生 detail/log 的路径不进入 adapter 的 stdout 或 evaluator 输出；文件保存在 `<results_root>/<job_id>/<session_id>/<task_id>/`。公共 RJob 层仍可能在结果 metadata 中加入 artifact 路径和日志摘要。使用持久挂载后，可从 launcher 可见的同一 storage source 读取这些文件。
- 当前共享接口不能由 env-only 代码写入 WT `ground_truth_answer` 或 `meta_json` 中 `eval` 下的 `context`；因此 evaluator 不把 ground truth、model answer 或 judge 语义字段放入 `EvalResult` 的 `artifacts` 冒充 context。真实 WT 契约验证必须等待共享层支持。
- 默认 RJob 的结果回传使用 `/app/results/<job_id>/<session_id>/safactory_result.json`，由公共 `manager/episode_common.py` 生成并通过 `SAFACTORY_RESULT_PATH` 注入；公共配置允许覆盖路径。父 launcher 与子 RJob 必须挂载同一个持久 storage source：父 launcher 将其挂载到工作区的 `./results`，子 RJob 的 target 固定为 `/app/results`。真实 source URI 由部署方在 private/global `--rjob-config` 的 `mount_config` 中提供，公共 per-agent start config 不定义 `mount_config`，也不保存真实 GPFS URI。
- RJob runner 会在启动 AgentCompass benchmark 前验证结果路径和 `/app/results` 挂载点（由 `AGENTCOMPASS_REQUIRE_RESULTS_MOUNT=1` 启用），缺失时非零退出。该检查只验证子容器的挂载和可写性，不能证明父子使用同一个 storage source。公共 RJob backend 只校验 Docker mounts 是否有 RJob 对应配置，不验证远程持久挂载，因此保留这项 adapter 检查。如覆盖结果路径，应保持 artifact 和原生 results 都在这个持久挂载下。
- 公开 diagnostic 仅验证 `special_pattern_check` + `openai_chat` + `host_process` 的框架链路，不证明其他 benchmark 的数据、镜像依赖、harness 组合或 judge 配置已经可 rollout。

## Runtime 镜像依赖与原生 LLM Judge 路由说明

- [Dockerfile.host-extras](../../env/agentcompass/Dockerfile.host-extras) 在基础镜像 `agentcompass-02`（固定 AgentCompass commit `d2c3e148902e948db3270fa34b2198fb1b10beb7`）上叠加原生宿主侧代码路径所需依赖，不改 revision、不升降级基础包：
  - `wget` / `unzip` / `git-lfs`（原生 loader 调用）
  - `frontier-engineering`、`wildclawbench`、`taubench` extras
  - `matplotlib`（SciCode test sample `80` 所需）
  - 按固定版本文档 `--no-deps` 安装的 `tau2` v1.0.1
- 原生 `dependency_spec`（`gdpval_ac`、`scicode`、`swebench_multilingual`、`swebench_verified`、`wildclawbench`）在 `agentcompass-d2c3e148-host-extras-01` 镜像内全部通过。Agent CLI（`openclaw`/`claude`/`codex`/`openhands`）与 Docker 不在此镜像内，属于原生 recipe 选择的各任务 sandbox 镜像。
- **原生 LLM judge 暂不启用（待框架确认）**：结果契约表中使用 LLM judge 的 benchmark 结果转换已实现，但 SAfactory 目前没有约定 episode 内辅助调用（judge、用户模拟器、embedding、搜索摘要）应如何路由和记录。固定版本的 judge 配置缺少 `base_url`/`api_key` 时会回落到主模型地址，也就是本 episode 的 Gateway session，会把含参考答案的 judge 调用混入策略轨迹和步数预算。因此 runner 在任何模型调用前拒绝这些 benchmark（`error_type=judge_routing_undefined`），不自行选择路由，也不静默混入主模型轨迹。接入方式由框架维护者确认后再启用。评分归一化表不是可运行组合矩阵。

## 标准开发、架构职责与离线测试细节

- 本目录最初基于公共层 `v2`（历史验收基线 `edd99ca`，当时 cloud 依赖为 `wt-data-platform-sdk` v0.7.3 / `dldb-v1.1.9`）完成接入；当前 `v2` 的 `requirements-cloud.txt` 已更新至 `wt-data-platform-sdk` v0.8.2，且 `core/data_manager/strategy/cloud_strategy_impl.py` 要求显式配置 GPFS 三角色 URI（`WT_SDK_LANDING_DB_URI`、`WT_SDK_SERVING_DB_URI`、`WT_SDK_ENV_CONFIG_DB_URI`），详见 [S3 + LanceDB 存储说明](../guides/S3+LanceDB-storage_CN.md)。
- 从仓库根目录运行，参照 Geo3K 的 request/result/evaluator 契约和 OpenRT 的原生 harness、RJob 文件分发及结果挂载。`runner_entrypoint` 的 `source` 相对 start YAML 解析；Docker `mounts` 中的 `source` 相对 launcher 当前工作目录解析。Docker 的 diagnostic 数据因此挂载 `./env/agentcompass/datasets/special_pattern_check`，结果挂载 `./results`。
- SQLite/cloud 都由公共 Gateway、Launcher、DataManager 和 RewardCommitter 管理。此目录不需要专用 cloud 启动器或存储代码。Evaluator 按 `env_name` 自动发现，不需要在 `env_params` 注册；它只读取已归一化的 metrics，不重新运行 benchmark，也不自行写数据库。session 关闭、轨迹读取、`reward`/`step_reward` 回写及资源释放均由公共框架执行。
- 部署 Cloud 依赖时需确认部署解释器版本和已安装 SDK 与 `requirements-cloud.txt` 一致，不能仅凭 `import` 成功判断兼容；尤其 `EnvConfigManager` 必须接受 `profile` 参数。
- Gateway 配置真实 `llm_routes` 时，当前 Gateway 不提供上游 model 别名映射，route key 应使用上游接受的 model 名，无需 monkey patch Gateway。
- 私有 `config.local.yaml` 沿用全局 RJob 配置，补充鉴权、配额/idle 标签及 results 的 `mount_config`。全局 `rjob` 下的 `gateway_base_url` 若非空会覆盖 CLI URL，必须是子 RJob 可达地址。公共 diagnostic 通过 `embedded_files` 分发其单条原生数据。
- 仅做审计/启动准备时不要执行 `launcher.py` 提交命令；RJob 的 `dry_run` 也不能保证 Launcher 不写数据库。省略 `--job-id` 时公共 Launcher 会生成新 ID。
- 离线单元测试（`python -B -m unittest discover -s tests/env/agentcompass -p 'test_*.py' -v`）中的外部执行使用替身；缺少 AgentCompass 时原生 registry/loader 测试会跳过。这不替代真实 Geo3K 基线和 AgentCompass diagnostic smoke test。
- 当前 runner 的成功结果 `step_count=1` 表示一次原生 case，不是多轮 harness 的实际模型请求数；实际调用需读取 Gateway 轨迹。步数预算只对已映射的 harness 注入，其他 harness 需要另行验证，不能据此宣称全部可用。

## 部署者首次准备共享数据机制（`prepare_shared_data.py`）

[prepare_shared_data.py](../../env/agentcompass/prepare_shared_data.py) 是唯一的数据准备与任务选择工具：不启动任务、不创建 session、不写数据库，也不新增启动入口。

在固定镜像（`host-extras`）内、共享数据根以读写方式挂载时执行，可多次执行：

```bash
/opt/venv/bin/python -B env/agentcompass/prepare_shared_data.py prepare \
  --benchmark <id> [--benchmark <id> ...] --data-dir <SHARED_ROOT>
```

### 内部流程与完整性校验

- 每个 benchmark 从固定模块指定的来源获取**完整原生数据树**（含附件、图片、评分资产），在 `<SHARED_ROOT>/.staging/<id>/` 中依次完成：下载/解压 → 原生 loader 校验 → 逐文件 SHA256 并写出待发布记录 → 将数据目录逐个 rename 到原生 `data_dir` 位置 → 最后写入 `<SHARED_ROOT>/.published/<id>.json`。只有正式记录存在时数据才算已发布。
- staging 不会因普通异常被删除；`state.json` 记录已完成阶段。无论是普通异常还是进程被强制终止，重新执行都会从最后完成的阶段继续：已完成的下载和哈希不重做，“数据已移动、记录未写完”也能补完。下载中途中断的部分文件不可信，会重新下载。
- 一个 benchmark 可能发布多个目录（如 GDPVal 的评分 baseline），每个目录都单独记录逐文件 SHA256 和元数据，快速检查和 `--verify-content` 都覆盖全部目录；缺少某个目录校验依据的记录不视为完整。
- 已完整下载的压缩包保存在 staging 的 `downloads/` 中，之后的哈希、解压或校验失败不会导致重新下载；重试时先检查已有压缩包，确认损坏后才重新下载。
- 正式记录包含来源、实际获取版本（模块未固定版本时为本次获取的 HF sha / git commit）、归档 SHA256、每个文件的 SHA256（内容完整性依据），以及每个文件的大小和 mtime（仅用于快速复用检查），并记录各阶段实际耗时。datasets/HF 留下的 `*.lock` 运行锁文件不计入资产。
- 重复执行默认只比对文件列表、大小和 mtime：能发现缺失、多出、大小变化或重写的文件，但**不证明内容完整**（保持大小和 mtime 的原位修改无法发现）。需要内容级校验时加 `--verify-content`，重新计算所有文件的 SHA256；输出的 `verification` 字段标明本次实际做的是哪一级。没有大小/mtime 元数据的旧记录，必须先通过完整内容校验，才会补写元数据并在 `amendments` 留痕。
- 校验不通过时报错，不覆盖、不修补；更新版本须发布到新目录。`--reconcile` 只在已记录资产内容全部不变时，补记记录后新增的文件，或删除早期记录中误收的运行锁文件条目，并在 `amendments` 留痕。
- 原生任务目录写入 `<SHARED_ROOT>/manifests/v2/`；更早版本的 `manifests/*.jsonl` 保留不动。目录行只含数据与原生参数，不含 harness 或 judge 等运行配置。

### 特殊 Benchmark 准备与离线运行约束

- **SciCode**：与其他 benchmark 使用同一命令（`--benchmark scicode`），可从空目录首次准备：题目定义与模板取自已安装的 SciCode 包内文件（不取压缩包中的副本；准备前先核对 SciCode 模块源码的固定 SHA256，这只校验关键源码文件，题目与模板本身没有独立固定哈希），官方压缩包只解出 `scicode/test_data.h5`，按固定大小/SHA256 校验，并逐项核对 HDF5 测试组与题目定义一致，再经原生 loader 校验后发布 validation/test 两个目录。下载缓存、staging、中断恢复和发布记录与其他 benchmark 相同。已有官方 HDF5 时可用 `--source <test_data.h5>` 复用而不下载（同样校验）。已存在但无发布记录的 `scicode/` 按固定 HDF5 与包内定义比对后接管，不改写文件。旧命令 [generate_dataset.py](../../env/agentcompass/generate_dataset.py) `--prepare`（`--reuse-h5` 对应 `--source`）仅为兼容保留，直接转调同一实现；目录写入 `manifests/v2/`，早期的 `manifests/scicode-validation.jsonl` 保持不动，仍可用 `generate_dataset.py --catalog` 读取。
- **skillsbench 与 special_pattern_check**：在固定版本没有下载源，需部署方用 `--source <目录>` 提供原生格式数据，同样经原生 loader 校验后发布；`status` 子命令会给出所需目录结构。
- **错误汇总与离线边界**：失败时输出结构化错误与 traceback 并以非零码退出；批量提交按 benchmark 汇总失败项。准备只在需要网络的部署环境（经集群代理）运行；使用者的 runner 关闭 HF 在线访问，缺数据时直接失败，不会向共享目录下载。目录行给出的 `data_dir` 必须是已存在的目录，runner 不会自动创建；路径不存在、不是目录或缺少必需文件时，在启动原生 CLI 前即失败（`error_type=asset_missing`），以免空目录掩盖挂载或配置错误。
- **缓存目录与只读挂载**：runner 把原生工作区、HF/XDG 缓存及 SealQA 的 datasets 缓存放到各 session 的 results 下，共享数据只读使用。
- **批量运行补充说明**：
  - `prepare_shared_data.py select` 的 `--judge-model` 仅为将来的 judge 接入保留；目录经版本/校验和检查，样本 ID 必须来自原生 loader 生成的目录，未知 ID 报错；`--limit N` 或 `--all` 可替代 `--sample-id`。
  - 每行保持一个原生 sample；`env_num: 1`，runner 强制 `sample_ids=[sample_id]`、`k=1`、原生 `task-concurrency=1`。SciCode 一个 sample 内可以有多个子步骤，共用一个 session；不能把整个 benchmark 放进一个 session，也不能把每个子步骤冒充独立 sample。
  - 示例中的 `--pool-size 1 --max-workers 1` 按模型路由并发上限 1 串行运行；提高并发前由部署者核实服务容量及路由限制。`max_steps=12` 覆盖整个 SciCode validation 的最大子步骤数。Gateway 的 `max_steps` 也必须足够（或设置为 `-1`），当前公共层不会自动从 Launcher 同步它。预算只对应 naive 模式的生成调用数，不限制 token；模型客户端及原生任务自动重试均为 0。
  - 默认整条 episode 超时 3600 秒、每个子步骤评测超时 1800 秒，沿用现有 start 的 2 CPU / 4 GiB。SciCode test sample `80` 需要 `matplotlib`，仅 `host-extras` 镜像提供。
  - 原生 detail 与 Landing 中的模型请求/响应必须按准确 job/session/model 身份核对，再读取 `reward`/`step_reward`。SciCode reward 为有效子题通过比例乘 10，可以为部分分；episode reward 的简单平均不等于按子题加权的官方总体分。close、summary 或等待函数返回不代替持久化证据。

## 历史文档与公共实现差异记录

> **归档说明**：以下条目记录自早期接入阶段与仓库文档的对比。其中第一条关于 [自定义环境指南](../guides/custom-environment_CN.md) 旧示例将 evaluator 路径写入 `env_params` 的问题已在 `v2` 文档中修复（现已明确说明由目录自动发现且不从 `env_params` 读取）。其余条目保留作为历史核对参考：

- ~~自定义环境指南中的旧示例仍将 evaluator 路径写入 `env_params`；当前 `evaluator/rule_evaluator.py` 只按环境目录发现 evaluator。AgentCompass 不采用旧示例。~~（`v2` 文档已更新同步）
- [评测指南](../guides/evaluation_CN.md) 写到 evaluator 缺失时跳过、异常或超时按零分回写；当前 `manager/simulation_worker.py` 在开启 evaluation 后会把缺失或失败的 evaluator 标记为失败，只有 evaluator 成功分支调用 reward commit。不要将 evaluator 返回的零分失败对象误认为已落库。
- [RJob 指南](../internal/rjob-mode_CN.md) 仍描述 Geo3K RJob 配置可能不存在；当前仓库已经包含两个 Geo3K RJob YAML。
- Gateway 的存储一致性检查对 SQLite 比较 DB 路径，对 cloud 仅比较后端类型，见 `manager/simulation_flow.py`。Cloud 的 profile、URI 和表名仍需部署者核对，不能只看 ready 状态。

## 已知限制与待验证项（公共层现状）

以下为公共层现状，均不属于本 env 的修复：

- **写入完成等待**：`evaluator/gateway_client.py` 的 `wait_telemetry_flush` 在 session 已关闭、查询不到或超时时都会返回，不能作为 Landing 已持久化的证据；验收以按 job/session 回查为准。
- **步数终态标记**：`gateway/telemetry.py` 在 `llm_step_index == max_steps` 时把 inference 记录同时标为 `is_truncated` 和 `is_session_completed`。命中预算的 episode 应结合原生结果解释，不能把该标志当作调用成功。
- **Cloud 周期 flush**：`_periodic_flush` 只处理取消，一般写入异常会终止后台 flush 任务。验收命令使用 `--disable-buffer` 规避，这不是修复。
- **分区创建/打开**：旧 `landing_test` 曾出现分区“创建报已存在、打开报不存在”的异常（dldb `open_table` 的并发创建回退）。在 v2 基线上用映射到新分区的 job 复测通过一次，不足以证明任意新分区并发安全。
- 旧基线上第二步顶层 `messages` 被第一步覆盖的问题来自已被上游删除的 `core/data_manager/image_processing.py` 前缀缓存；v2 基线复测见下文。

## 验收记录

| 范围 | 状态 |
| --- | --- |
| `special_pattern_check` + `openai_chat` + `host_process` 单条 diagnostic | 旧基线真实通过；v2 基线未复测 |
| `scicode` + `scicode_tool_use(naive)` + `host_process`，validation `1`、`19` | v2 基线真实通过 |
| 其他 benchmark 与组合 | 未接入或未验收，见 [共享数据准备状态](../../env/agentcompass/DATA_READINESS.md) |

SciCode 复测（v2 基线 `edd99ca`，GLM，`v2_landing_test`）：标准 Launcher 报告 2/2 成功，共 3 次模型调用。在挂载共享 results 的 worker 上读取原生 detail，与按 job 回查的 Landing 逐条比对：每条 inference 记录的顶层 `messages`、`meta_json` 中请求快照的 messages 都等于原生该步输入，`response` 的回答和 reasoning 等于原生输出，HTTP 均为 200，request ID 无重复，无 synthetic stop。两个终态 `reward`/`step_reward` 均为 10，与原生 1/1、2/2 子题一致；多步任务的非终态记录为 `reward=null`、`step_reward=0`。job 映射到此前不存在的 Landing 分区，运行中创建成功。原生结果、Landing 快照和比对记录保留在部署侧，不进入 PR。
