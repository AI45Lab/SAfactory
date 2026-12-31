# 文档维护守则（Docs Agent Guardrails）

所有修改 `docs/` 或变更用户可见行为的 PR 都必须遵循本规范。

## 1. 双语规范（中文优先）

- **中文为主源**：本仓库以简体中文文档（`*_CN.md`）作为第一维护源。
- **先中文、再英文**：新增或修改文档时，先更新 `*_CN.md`，再同步更新对应的英文 `*.md` 文件，保持章节结构、命令与配置字段一致。
- **站点路由**：VitePress 通过 `docs/.vitepress/config.mts` 中的 `rewrites` 自动将 `*_CN.md` 映射到根路径 `/`、将 `*.md` 映射到 `/en/`。新增页面时需同步更新中英文两套 sidebar。

## 2. 文档深度与归档规范

- **主文档聚焦用法与配置**：主文档面向使用者与接入者，重点写清楚“怎么用、怎么配、怎么接入、常见排障”。
- **不抄全量 CLI 参数**：提及 Launcher 参数时只保留高频核心参数，完整参数列表统一引导至 `python launcher.py --help`。
- **归档而非删除**：深度内部实现机制、全量参数转储、历史/废弃规格不要直接删除，也不要堆在主文档中；应迁入 `docs/archive/`（规则见 `docs/archive/README.md`），并在原主文档中保留清晰链接。

## 3. Code -> Doc 影响矩阵

修改下列代码路径且涉及用户可见行为、配置字段、环境变量、接口或运行时约束时，应检查并更新对应文档：

| 代码路径 | 对应中文主文档 | 对应英文同步文档 |
| --- | --- | --- |
| `args.py` | `docs/reference/configuration_CN.md` | `docs/reference/configuration.md` |
| `gateway/*`, `Dockerfile.gateway` | `docs/reference/gateway_CN.md`, `docs/reference/configuration_CN.md` | `docs/reference/gateway.md`, `docs/reference/configuration.md` |
| `core/data_manager/*` | `docs/guides/data-manager_CN.md`, `docs/guides/S3+LanceDB-storage_CN.md` | `docs/guides/data-manager.md`, `docs/guides/S3+LanceDB-storage.md` |
| `clusters/sandbox*` | `docs/internal/sandbox-mode_CN.md`, `docs/reference/configuration_CN.md` | `docs/internal/sandbox-mode.md`, `docs/reference/configuration.md` |
| `clusters/rjob*` | `docs/internal/rjob-mode_CN.md`, `docs/reference/configuration_CN.md` | `docs/internal/rjob-mode.md`, `docs/reference/configuration.md` |
| `evaluator/*`, `manager/simulation_worker.py` | `docs/guides/evaluation_CN.md` | `docs/guides/evaluation.md` |
| `env/<name>/*` | `docs/reference/environments_CN.md`, `docs/guides/custom-environment_CN.md` | `docs/reference/environments.md`, `docs/guides/custom-environment.md` |
| `rl/*` | `docs/guides/rl-training_CN.md` | `docs/guides/rl-training.md` |

## 4. 本地验证命令

提交文档相关 PR 前，请在仓库根目录执行：

```bash
# 1. 验证 VitePress 构建无报错、无死链
npm --prefix docs run docs:build

# 2. 检查中英文档同步状态及核心代码路径对应的文档覆盖提示
python3 scripts/check_docs_pr.py
```
