# AgentCompass 环境

这个 adapter 用于在 SAfactory 中运行 AgentCompass benchmark。每行 JSONL 选择一个 benchmark、harness、environment 和 sample，并作为一个独立 episode 运行。

> 深入的结果契约细节、`prepare_shared_data.py` 内部部署流程、历史文档差异、公共层已知限制与验收记录已归档至 [AgentCompass 详细说明与归档](../../docs/archive/agentcompass-details.md)；28 个 benchmark 的数据与运行状态见 [共享数据准备状态](DATA_READINESS.md)。

## 数据格式

`sample_id` 必须是对应 benchmark 中真实存在的样本 ID。数据位置和各组件参数放入对应的参数对象。

```json
{
  "task_id": "unique-task-id",
  "benchmark": "benchmark-id",
  "harness": "harness-id",
  "environment": "host_process",
  "sample_id": "exact-sample-id",
  "data_dir": "/app/data/agentcompass",
  "benchmark_params": {},
  "harness_params": {},
  "environment_params": {},
  "model_params": {},
  "timeout_seconds": 1800
}
```

- `data_dir` 是原生 CLI 的数据根目录，与 Launcher 读取的任务清单不同，仅在 benchmark 需要时填写；diagnostic 保持 `benchmark_params.dataset_dir`。
- 每行保持一个原生 sample（`env_num: 1`），runner 强制 `sample_ids=[sample_id]`、`k=1`、原生 `task-concurrency=1`。

## 快速开始

### 1. 前置配置与 Cloud 存储

从仓库根目录运行。Cloud 存储依赖按仓库 cloud requirements 固定（当前为 `wt-data-platform-sdk` v0.8.2），完整存储说明见 [S3 + LanceDB 存储](../../docs/guides/S3+LanceDB-storage_CN.md)。

Gateway 和 Launcher 必须加载同一份私有环境配置（切勿将凭证提交到 Git）。当前 `core/data_manager/strategy/cloud_strategy_impl.py` 要求配置 `WT_SDK_PROFILE` 以及三个 GPFS 角色 URI（旧版单 URI `WT_SDK_DB_URI` 不再满足初始化检查）：

```bash
set -a
source .env   # 如配置在仓库外，替换为实际私有文件路径
set +a
export WT_SDK_PROFILE=test
export WT_SDK_LANDING_DB_URI="<GPFS_LANDING_DB_URI>"
export WT_SDK_SERVING_DB_URI="<GPFS_SERVING_DB_URI>"
export WT_SDK_ENV_CONFIG_DB_URI="<GPFS_ENV_CONFIG_DB_URI>"
```

从 `configs/config.gateway.example.yaml` 派生私有 Gateway 配置，设置 `storage_type: cloud`、`storage_config: {}`（删除 SQLite 的 `db_url`，不要保留旧表名覆盖），并配置真实 `llm_routes` 后启动 Gateway（`WT_SDK_PROFILE=test` 时日志应显示 `v2_landing_test`）：

```bash
python -m gateway --config "$GATEWAY_CONFIG"
```

### 2. Diagnostic 快速验证（RJob / Docker / 离线单测）

准备私有 `config.local.yaml`（补充鉴权、配额及 results 的 `mount_config`，子 RJob 固定挂载到 `/app/results`）。完成配置后提交单条 diagnostic（会实际写入数据库，仅审计准备时勿执行）：

```bash
: "${GATEWAY_BASE_URL:?设置集群可达的 Gateway session root}"
: "${ROUTE:?设置与 Gateway llm_routes 一致的上游 model 名}"
python launcher.py \
  --mode rjob --rjob-config config.local.yaml \
  --agent-config env/agentcompass/agentcompass_config.rjob.yaml \
  --agent-start-config env/agentcompass/agentcompass_start.rjob.yaml \
  --storage-type cloud \
  --gateway-base-url "$GATEWAY_BASE_URL" --llm-model "$ROUTE" \
  --enable-evaluation --pool-size 1 --max-workers 1 --multiplier 1 \
  --max-steps 1 --agent-start-timeout-s 1800
```

- **Docker 模式**：改用 `agentcompass_config.yaml`、`agentcompass_start.yaml` 和 `--mode docker`；SQLite 模式需同时将 Gateway 切换为相同 SQLite URI，并向 Launcher 传入 `--storage-type sqlite --db-path`。
- **离线单元测试**（不创建 Gateway、RJob 或数据库）：

```bash
python -B -m unittest discover -s tests/env/agentcompass -p 'test_*.py' -v
```

### 3. 真实 Benchmark 日常运行（复用共享数据）

部署者先在集群内用 [prepare_shared_data.py](prepare_shared_data.py) `prepare` 发布共享数据（详细 staging/校验/SciCode 准备流程见 [归档说明](../../docs/archive/agentcompass-details.md#部署者首次准备共享数据机制prepare_shared_datapy)）。使用者取得共享数据读权限后，用 Launcher Python 从已发布目录选任务：

```bash
: "${LAUNCHER_PY:?设置 Launcher Python 路径}"
: "${SHARED_ROOT:?设置部署者提供的共享版本目录绝对路径}"
: "${TASK_MANIFEST:?设置本次任务清单输出路径，不能覆盖已有文件}"
"$LAUNCHER_PY" -B env/agentcompass/prepare_shared_data.py select \
  --catalog "$SHARED_ROOT/manifests/v2/scicode-validation.jsonl" \
  --harness scicode_tool_use --harness-params '{"mode": "naive"}' \
  --sample-id 1 --sample-id 19 --output "$TASK_MANIFEST"
```

在 `agentcompass_config.rjob.yaml` 的私有副本中将 `dataset` 改为 `TASK_MANIFEST` 绝对路径、将 `env_image` 改为下方 `host-extras` 镜像（保持 `env_num: 1`、`dataset_load_mode: eager`），随后提交运行：

```bash
: "${PRIVATE_ENV:?设置部署者提供的私有环境文件路径（含 WT_SDK_* 三角色 URI）}"
: "${RJOB_CONFIG:?设置含共享数据与 results 挂载的私有 RJob 配置路径}"
: "${AGENT_CONFIG:?设置已选择本次 dataset 的标准 env 配置路径}"
: "${GATEWAY_BASE_URL:?设置子 RJob 可达的 Gateway session root}"
: "${GATEWAY_HOST:?设置 Gateway 实际主机名或 IP，用于 NO_PROXY}"
: "${ROUTE:?选择部署者已配置的模型 ID}"
: "${JOB_ID:?设置本次独立 job ID，不能复用旧 ID}"
set -a
source "$PRIVATE_ENV"
set +a
export WT_SDK_PROFILE=test
export NO_PROXY="${NO_PROXY:-${no_proxy:-}},$GATEWAY_HOST,127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
"$LAUNCHER_PY" launcher.py --job-id "$JOB_ID" \
  --mode rjob --rjob-config "$RJOB_CONFIG" \
  --agent-config "$AGENT_CONFIG" \
  --agent-start-config env/agentcompass/agentcompass_start.rjob.yaml \
  --storage-type cloud --gateway-base-url "$GATEWAY_BASE_URL" --llm-model "$ROUTE" \
  --enable-evaluation --pool-size 1 --max-workers 1 --multiplier 1 \
  --max-steps 12 --agent-start-timeout-s 3600 --disable-buffer
```

## 核心配置与运行镜像

### 运行镜像（Linux/AMD64，Python 3.12）

- **固定 AgentCompass commit**：`d2c3e148902e948db3270fa34b2198fb1b10beb7`
- **基础镜像**：
  - `registry.h.pjlab.org.cn/ailab-evobox-evobox_cpu/benches:agentcompass-02`
  - `registry.h.pjlab.org.cn/ailab-evobox-evobox_cpu/benches@sha256:61e6f2b7c3e92d51981bcfd48b159964c5a40519c5d0c6b06166a2897ed324f2`
- **Host-extras 镜像**（由 [Dockerfile.host-extras](Dockerfile.host-extras) 构建，补充原生宿主侧依赖与 `matplotlib`/`tau2`）：
  - `registry.h.pjlab.org.cn/ailab-evobox-evobox_cpu/benches:agentcompass-d2c3e148-host-extras-01`
  - `registry.h.pjlab.org.cn/ailab-evobox-evobox_cpu/benches@sha256:832a3ee0606e19c59360a6c9abbf63909d0d3dfc357f039e27eae01e5ac29d60`

### 共享数据与 Results 挂载映射

在私有全局 `rjob.mount_config` 中同时挂载共享数据（只读，`<DATA_OWNER>` 为发布者）与个人 results（可写）；公共 per-agent start 不定义 `mount_config`。

| 用途 | Launcher 可见路径 | RJob 挂载源 | 容器路径 |
| --- | --- | --- | --- |
| 共享数据（只读） | `/mnt/shared-storage-user/<DATA_OWNER>/agentcompass-data/d2c3e148` | `gpfs://gpfs1/<DATA_OWNER>/agentcompass-data/d2c3e148` | `/app/data/agentcompass` |
| 个人 results（可写） | Launcher 工作目录下的 `./results` | 使用者自己的 results URI | `/app/results` |

### 关键环境变量与安全边界

- `AGENTCOMPASS_ALLOWED_ENVIRONMENTS`：默认只允许 `host_process`，启用其他 environment 必须显式配置。
- `AGENTCOMPASS_REQUIRE_RESULTS_MOUNT`：RJob 配置设为 `"1"`，启动前验证 `/app/results` 挂载与 `SAFACTORY_RESULT_PATH` 可写性。
- 主模型始终通过当前 episode 的 Gateway session 路由；Evaluator 按 `env_name` 自动发现，无需在 `env_params` 注册。
- **原生 LLM judge 暂不启用（待框架确认）**：在框架明确 episode 内辅助调用（judge 等）的路由与记录规范前，runner 会在模型调用前拒绝需要 LLM judge 的 benchmark（`error_type=judge_routing_undefined`），避免把含参考答案的 judge 调用混入主模型轨迹。详情见 [归档说明](../../docs/archive/agentcompass-details.md#runtime-镜像依赖与原生-llm-judge-路由说明)。

## 已验证结果契约

下列 13 个 ID 直接来自固定 AgentCompass revision 的 registry 和 benchmark/scorer 源码（无 alias），其余 15 个 benchmark 尚无结果转换且 runner fail closed。该表仅说明评分归一化映射，不代表可运行组合矩阵（详见 [共享数据准备状态](DATA_READINESS.md) 与 [归档说明](../../docs/archive/agentcompass-details.md#结果契约细节结果挂载与-wt-共享层约束)）。

| Benchmark ID | Source-proven result family | SAfactory normalization |
| --- | --- | --- |
| `browsecomp` | `LLMJudgeScorer` | native boolean `correct` → 10/0 |
| `browsecomp_zh` | `LLMJudgeScorer`（与 browsecomp 相同的 evaluate） | native boolean `correct` → 10/0 |
| `deepsearchqa` | `DeepSearchQAScorer` | native boolean `correct` → 10/0 |
| `frontierscience` | olympiad judge or research rubric | olympiad 10/0; research native 0–10 total |
| `gaia` | `LLMJudgeScorer`（仅 text 模态） | native boolean `correct` → 10/0 |
| `hle` | `LLMJudgeScorer` | native boolean `correct` → 10/0 |
| `hle_verified` | `LLMJudgeScorer` | native boolean `correct` → 10/0 |
| `scicode` | SciCode evaluation | native subproblem fraction 0–1 → 0–10 |
| `sealqa` | official SEALQA A/B/C scorer | native boolean `correct` → 10/0 |
| `sgi_deep_research` | `LLMJudgeScorer` | native boolean `correct` → 10/0 |
| `special_pattern_check` | analyzer-derived boolean `correct` | 10/0 |
| `swebench_verified` | evaluator `completed`/`resolved` | native `resolved` → 10/0 |
| `xbench_deepsearch` | exact-match 短路或 `xbench_llm_judge` | native boolean `correct` → 10/0 |

## 深入文档与归档

- [AgentCompass 实现细节、部署机制与历史验收归档](../../docs/archive/agentcompass-details.md)：包含完整结果契约细则、`Dockerfile.host-extras` 依赖与 LLM judge 路由说明、`prepare_shared_data.py` staging/校验/SciCode 准备机制、历史文档差异、公共层已知限制以及验收记录。
- [共享数据准备状态](DATA_READINESS.md)：28 个 benchmark 的数据、评分资产、依赖与验收状态。

## 相关文档

- [仓库 README](../../README_CN.md)
- [Cloud 存储（S3 + LanceDB）](../../docs/guides/S3+LanceDB-storage_CN.md)
- [配置说明](../../docs/reference/configuration_CN.md)
- [自定义环境](../../docs/guides/custom-environment_CN.md)
- [评测说明](../../docs/guides/evaluation_CN.md)
- [RJob 模式](../../docs/internal/rjob-mode_CN.md)
- [Gateway](../../docs/reference/gateway_CN.md)
- [数据管理](../../docs/guides/data-manager_CN.md)
- [标准环境说明](../../docs/reference/environments_CN.md)
- 参考实现：`env/geo3k/` 和 `env/openrt/` 下的 runner、rule evaluator、config/start YAML。
