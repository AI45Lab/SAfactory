# 文档归档规范（Archive Policy）

`docs/archive/` 用于保留仍有参考价值、但不适合直接堆叠在主文档中的深度内容。核心原则是：**归档并从主文档链接，而不是直接删除**。

## 什么内容应该放进 `docs/archive/`

1. **深度内部实现机制**：例如底层并发调度细节、内部状态机推导、历史排障记录等，面向核心维护者而非普通使用者。
2. **完整 CLI 参数转储或长配置清单**：主文档应保持精简并引导用户执行 `python launcher.py --help`；若确需静态快照，请归档到此目录。
3. **已废弃或历史版本规格**：例如旧版接口协议、迁移前的存储/运行时说明，方便追溯历史决策。

## 归档约定

- **文件命名**：建议使用清晰的小写短横线文件名（如 `gateway-internal-mechanics_CN.md`），中文为主，必要时补充英文版。
- **主文档外链**：将内容迁入 `docs/archive/` 后，必须在对应主文档中保留一条指向该归档文件的说明链接。
- **侧边栏位置**：归档目录位于 VitePress 侧边栏最底部且默认折叠，不影响常规阅读路径。

## 当前归档索引

暂无已归档的历史拆解文档（后续 PR 1–4 拆分模块深度内容时将逐步补充索引）。

---

## English Summary

`docs/archive/` preserves deep technical content that should not clutter user-facing docs. **Archive and link from main docs instead of deleting.**

- **What belongs here**: deep internal implementation mechanics, static full CLI flag dumps (main docs should point to `python launcher.py --help`), and deprecated/historical specifications.
- **Conventions**: use descriptive kebab-case filenames, always leave a reference link in the originating main doc, and list new entries in the index above. The Archive section stays collapsed at the bottom of the VitePress sidebar.
