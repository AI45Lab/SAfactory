---
layout: home

hero:
  name: SAfactory
  text: 智能体评测、轨迹采集与 RL 训练基础设施
  tagline: 以统一运行契约调度 Docker / RJob / Sandbox 外部环境，通过 OpenAI 兼容 Gateway 采集轨迹并接入强化学习训练。
  actions:
    - theme: brand
      text: 接入自定义环境
      link: /guides/custom-environment
    - theme: alt
      text: CLI 与配置参考
      link: /reference/configuration
    - theme: alt
      text: GitHub 仓库
      link: https://github.com/AI45Lab/SAfactory

features:
  - title: 快速开始 & 使用指南
    details: 了解如何接入自定义环境、编写 Rule Evaluator、查询轨迹数据以及对接 Slime RL 训练。
    link: /guides/custom-environment
    linkText: 查看指南
  - title: 多运行时调度
    details: 一套环境适配同时支持本地 Docker、集群 RJob 与 OpenSandbox 运行时。
    link: /internal/rjob-mode
    linkText: 查看运行时
  - title: 支持的环境与配置参考
    details: 查看内置环境矩阵、Geo3K 标准路径、Gateway 路由与 Launcher 配置入口。
    link: /reference/environments
    linkText: 查看参考
  - title: 归档文档（Archive）
    details: 深度实现机制、完整参数转储和历史规格统一归档保留，避免主文档冗长。
    link: /archive/
    linkText: 查看归档规范
---

## 文档导航

- **使用指南**：[自定义环境接入](/guides/custom-environment) · [Rule Evaluator 评测](/guides/evaluation) · [强化学习训练](/guides/rl-training) · [数据管理器](/guides/data-manager) · [S3 + LanceDB 存储](/guides/S3+LanceDB-storage)
- **运行时**：[RJob 模式](/internal/rjob-mode) · [Sandbox 模式](/internal/sandbox-mode)
- **环境与参考**：[支持的环境](/reference/environments) · [CLI 与配置参数](/reference/configuration) · [Gateway 参考](/reference/gateway)
- **归档**：[归档规范与索引](/archive/)
