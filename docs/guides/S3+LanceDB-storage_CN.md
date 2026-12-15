# Cloud (GPFS + S3) + LanceDB 存储

Safactory 可以通过 `wt-data-platform-sdk` 将轨迹和环境数据持久化到基于 LanceDB 的云存储平台：当前主线架构使用 **GPFS** 承载 `landing` 与 `env-config` 数据库、使用 **S3** 承载 `serving` 数据库。SQLite 仍是默认的本地存储策略；云存储可选依赖单独维护在 `requirements-cloud.txt` 中（支持 Python 3.10–3.12）。

## 安装依赖

安装可选依赖：

```bash
pip install -r requirements-cloud.txt
```

## 环境变量与三角色 URI 配置

创建本地 `.env` 文件并填写三个必需的数据库 URI（请勿提交包含凭证的文件）。GPFS 目录必须在容器内以**相同路径读写挂载**：

```bash
# 可选值：test 或 production（prod）
WT_SDK_PROFILE=test

# 三个角色 URI 均必须非空，否则 CloudStrategy 初始化会报错
WT_SDK_LANDING_DB_URI=/path/to/gpfs/landing_db
WT_SDK_SERVING_DB_URI=s3://YOUR_SERVING_DATABASE
WT_SDK_ENV_CONFIG_DB_URI=/path/to/gpfs/env_config_db

# S3 访问凭证（用于 serving URI 配置与可选媒体上传/下载）
WT_SDK_S3_ENDPOINT=https://YOUR_S3_ENDPOINT
WT_SDK_S3_ALLOW_HTTP=true
AWS_ACCESS_KEY_ID=YOUR_ACCESS_KEY
AWS_SECRET_ACCESS_KEY=YOUR_SECRET_KEY
AWS_EC2_METADATA_DISABLED=true
```

启动 Gateway 和 Launcher 前，将 `.env` 加载到进程环境：

```bash
set -a
source .env
set +a
```

## 启用 Cloud 模式与默认表名

在 Gateway 配置（参考 `configs/config.gateway.example.yaml`）中将 `storage_type` 设置为 `cloud`，并在启动 `launcher.py` 时传入 `--storage-type cloud`（此时 `--db-path` 会被忽略）。

`WT_SDK_PROFILE` 决定默认表名（通常应在 `storage_config` 中省略显式表名）：

- `test`：选择 `landing_test`、`serving_test` 与 `env_test`。
- `production` / `prod`：选择 `wt_landing`、`wt_serving` 与生产环境配置表。

Safactory 本身不查询也不修改 serving 表（serving 的发布与撤回属于数据平台职责），但 `WT_SDK_SERVING_DB_URI` 仍是 SDK 初始化必需项。如需覆盖默认表名，可在 Gateway `storage_config` 中设置 `landing_table` 或 `env_config_table`，但通常建议省略以跟随 `WT_SDK_PROFILE`。

完整 SDK 配置与表说明请参阅 [AI45Lab/wt-data-platform-sdk](https://github.com/AI45Lab/wt-data-platform-sdk)。早期基于纯 S3 `WT_SDK_DB_URI` 的配置与旧表名记录已归档至 [云存储旧版 S3 配置归档](../archive/cloud-storage-s3-legacy.md)。
