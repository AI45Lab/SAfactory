# SAfactory Agent 开发与文档守则

本文件适用于在 `AI45Lab/SAfactory` 仓库中工作的 AI Coding Agents（Codex、Cursor、OpenCode 等）。

## 仓库核心结构

- `launcher.py` / `args.py`：主入口与 CLI 参数定义。
- `gateway/` / `Dockerfile.gateway`：OpenAI 兼容模型路由、session 管理与轨迹 telemetry。
- `core/data_manager/`：SQLite 与 S3 + LanceDB 云存储策略、写入缓冲与表结构管理。
- `clusters/`：Docker（`docker_clusters.py`）、RJob（`rjob_cluster.py`）、Sandbox（`sandbox_cluster.py`）运行时调度。
- `evaluator/` & `manager/simulation_worker.py`：Rule evaluator 发现、评分与 reward 写回。
- `env/<name>/`：外部环境 runtime adapter 与环境内 `rule_evaluator.py`。
- `rl/`：Buffer Server、Slime generator 与 RL 训练桥接。
- `docs/`：VitePress 双语文档站点（中文主文档 + 英文同步）。
- `skills/safactory-workflows/SKILL.md`：环境接入、契约测试与 RL workflow 专项技能。

## 开发与变更守则

1. **先读局部约定**：修改 `docs/` 或影响用户用法/配置/接口的代码前，必须遵循 `docs/AGENTS.md` 中的双语规则、归档规则与 Code -> Doc 影响矩阵。
2. **保持改动聚焦**：严格按需求最小化修改，不顺手重构无关模块，不引入未要求的依赖。
3. **环境接入与验证**：新增或修改 `env/<name>/` 时，优先参考 `skills/safactory-workflows/SKILL.md` 并运行 `python skills/safactory-workflows/scripts/check_environment.py --env env/<name>`。
4. **Node 依赖隔离**：文档站点的 `package.json`、`package-lock.json` 与 `node_modules/` 仅放在 `docs/` 下，保持 Python 仓库根目录整洁。

## 本地验证命令

- 构建文档站并检查死链：
  ```bash
  npm --prefix docs run docs:build
  ```
- 检查当前改动涉及的中英同步与 Code -> Doc 覆盖提示：
  ```bash
  python3 scripts/check_docs_pr.py
  ```
