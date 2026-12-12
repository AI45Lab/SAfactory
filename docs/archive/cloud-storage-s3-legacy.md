# Cloud Storage Legacy S3 Configuration (Archive)

本文档归档 Safactory 早期版本中基于纯 S3 URI（`WT_SDK_DB_URI`）的云存储配置说明与旧表名映射，仅供历史排查与迁移参考。当前主线的 GPFS + S3 三角色 URI 配置请参见 [云存储指南（中文）](../guides/S3+LanceDB-storage_CN.md) 或 [Cloud Storage Guide (EN)](../guides/S3+LanceDB-storage.md)。

---

## 旧版纯 S3 `.env` 配置（已废弃）

早期 `wt-data-platform-sdk` 版本通过单一 `WT_SDK_DB_URI` 与 `WT_SDK_ENV_CONFIG_DB_URI` 均指向 S3 数据库：

```bash
# 可选值：production 或 test
WT_SDK_PROFILE=test
WT_SDK_DB_URI=s3://YOUR_DATA_DATABASE
WT_SDK_ENV_CONFIG_DB_URI=s3://YOUR_ENV_CONFIG_DATABASE
WT_SDK_S3_ENDPOINT=https://YOUR_S3_ENDPOINT
WT_SDK_S3_ALLOW_HTTP=true
AWS_ACCESS_KEY_ID=YOUR_ACCESS_KEY
AWS_SECRET_ACCESS_KEY=YOUR_SECRET_KEY
AWS_EC2_METADATA_DISABLED=true
```

加载环境变量后，将 Gateway `storage_type` 设为 `cloud` 并以 `--storage-type cloud` 启动 `launcher.py`：

```bash
set -a
source .env
set +a
```

## 旧版 Profile 表名映射

| `WT_SDK_PROFILE` | 旧 Landing 表名 | 旧 Env-Config 表名 | 说明 |
|------------------|-----------------|---------------------|------|
| `test` | `v2_landing_test` | `env_config_test` | 早期 S3 测试表 |
| `production` / `prod` | `wind_tunnel_landing` | `evaluation_env_config` | 早期 S3 生产表 |

> 注：在 `core/data_manager/cloud_delete_guard.py` 中，`wind_tunnel_landing` 仍与当前生产表 `wt_landing` 一同被识别为生产目标，用于防止误删。

## 迁移到当前 GPFS 三角色配置

当前 `origin/v2`（依赖 `wt-data-platform-sdk @ v0.8.2`）要求同时提供以下三个非空环境变量，否则 `CloudStrategy.init()` 会直接报错：

- `WT_SDK_LANDING_DB_URI`：Landing 数据库路径（GPFS 路径，容器内需读写挂载至相同路径）
- `WT_SDK_SERVING_DB_URI`：Serving 数据库 URI（S3 路径，SDK 初始化必需；Safactory 本身不读写 serving 表）
- `WT_SDK_ENV_CONFIG_DB_URI`：Env-Config 数据库路径（GPFS 路径）

当前默认表名由 `WT_SDK_PROFILE` 决定：`test` 对应 `landing_test` / `serving_test` / `env_test`；`production` / `prod` 对应 `wt_landing` / `wt_serving` 及生产环境配置表。
