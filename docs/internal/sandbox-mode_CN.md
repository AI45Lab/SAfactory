# Sandbox 模式

Sandbox 模式是与 Docker、RJob 平级的 rollout runtime。Safactory 直接通过 DeepEnv OpenSandbox REST API 创建 Sandbox Instance，再使用 OpenSandbox SDK 连接实例并执行 agent runner，在 rollout 和可选 evaluation 完成后删除实例。实例直接使用 agent config 的 `env_image` 并携带 `extensions.project` 创建，不经过 Environment 模板（`environmentId`）；配置中出现 `environment_id`、`environmentId`、`required_mount_paths`、`creation_mode` 或 `protected_execd` 会在加载时直接报错。

## 前置条件

1. agent config 的 `env_image` 镜像必须在 `sandbox.command_port` 上运行 execd（默认 `44772`）。Safactory 在直接调用 REST API 创建实例时声明该 TCP 端口（当前锁定的 `opensandbox==0.1.9` 无法在 SDK 中传入 `ports`）。镜像运行 execd 与平台声明端口均为 SDK 命令和文件访问的必要条件。
2. Safactory 显式把项目 AFS 根目录挂载到 `/sandbox-data`，并把 `results` 子目录挂载到 `/sandbox-data/results`，两处均设置 `readOnly: false`。自定义 `sandbox.volumes` 会替换默认输入挂载；Safactory 保留自定义条目并在缺少结果挂载时自动补齐。声明任意 `volumes` 会关闭平台隐式项目挂载，因此必须显式列出 agent 需要的所有输入挂载。Docker 本地 bind mount 不会自动转换；`volumes` 写法可参考 `configs/config.sandbox.example.yaml`。
3. Sandbox 必须能访问 `sandbox.gateway_base_url`，且全局 `sandbox.network.allow` 必须显式放行 Gateway 所在地址或域名。

安装依赖并设置认证：

```bash
pip install -r requirements.txt
export OPEN_SANDBOX_API_KEY='<ak>:<sk>'
export OPEN_SANDBOX_PROJECT='ailab-evobox'
```

## 配置

复制 `configs/config.sandbox.example.yaml`，填写集群可访问的 `gateway_base_url` 与 `sandbox.network.allow`。当前控制面入口为 `http://deepenv.sandbox.pjlab.org.cn`：`domain` 只填写主机名（不含协议、路径或 `/v1`，也接受完整 URL），`protocol` 使用 `http`。运行时从 `api_key_env`（默认 `OPEN_SANDBOX_API_KEY`）读取 AK:SK 并通过 `OPEN-SANDBOX-API-KEY` header 发送；`project` 留空时从 `project_env`（默认 `OPEN_SANDBOX_PROJECT`）读取。项目必须是当前用户有权限的 short workspace name（例如 `ailab-evobox`）。凭证保存在环境变量中。

### 网络出站策略（`sandbox.network`）

Sandbox 模式默认执行严格出站拒绝（`defaultAction: deny`），所有通过 `launcher.py --mode sandbox` 创建的实例统一受全局 `sandbox.network` 约束：

```yaml
sandbox:
  network:
    allow:
      - "10.0.0.10"          # Gateway IP、CIDR、域名或 "*.example.com"（不可含协议/端口）
    deny: []
```

- `sandbox.network.allow` 为**必填项**：缺失或为空（或被 `sandbox.network.deny` 覆盖导致无有效放行规则、或显式拒绝 Gateway）时，连通性检查会直接抛出 `RuntimeConfigurationError`。
- `deny` 仅用于收窄 `allow`；实例创建后 Safactory 会轮询校验 `/v1/sandboxes/{sandbox_id}/network-policy` 与全局策略完全一致，并通过容器内 Python 探测与 Gateway 的 TCP 连通性。
- agent start config 禁止覆盖 `sandbox.network`（出现 `network`、`network_policy` 或 `networkPolicy` 会在加载时报错）。

### 输入存储（`input_storage.s3_profiles`）

需要由 Launcher 侧通过预签名 S3 URL 准备输入数据（如 Harbor S3 bundle）时，可在 `--sandbox-config` 的**顶层**（不可嵌套在 `sandbox:` 下）配置 `input_storage`：

```yaml
input_storage:
  prepare_timeout_s: 900.0
  max_concurrent_preparations: 4
  s3_profiles:
    my_profile:
      endpoint_url: "https://YOUR_S3_ENDPOINT"
      bucket: "your-bucket"
      prefix: "path/prefix"
      region_name: "us-east-1"
      addressing_style: "path"
      access_key_id_env: "YOUR_S3_ACCESS_KEY_ID"
      secret_access_key_env: "YOUR_S3_SECRET_ACCESS_KEY"
      session_token_env: ""
      url_ttl_s: 1800
```

- `addressing_style` 必须为 `path`，`url_ttl_s` 范围为 `1`–`604800` 秒。
- 凭证字段只填写环境变量名，且同一 profile 内各凭证环境变量名不可重复。

### Agent 覆盖与嵌入式文件（`sandbox.embedded_files`）

多 agent 场景可以在 agent start config 中覆盖资源、扩展和挂载设置。Harbor 等需要 Docker-in-Sandbox 的 agent 应配置 `extensions.runtimeClassName: sysbox-runc`，并使用包含 Docker 及其依赖的镜像。需要 FUSE 时另行配置 `extensions.fuse: "true"`；扩展字段值使用字符串。Geo3K 使用同一套 runtime 契约：

```yaml
agent_name: geo3k

container:
  workdir: /workspace
  runner_entrypoint:
    source: ./runner.py
    target: /work/safactory/runner.py
    command: "python /work/safactory/runner.py"

sandbox:
  volumes:
    - name: project-default-afs
      mountPath: /sandbox-data
      readOnly: false
  embedded_files:
    - source: ./helper.py
      target: /work/safactory/helper.py
```

- `runner_entrypoint.source` 指定的本地文件会自动加入 `sandbox.embedded_files`，在实例 bootstrap 阶段写入 `/work/safactory/instances/<sandbox-id>/<runner-filename>`，并将执行命令中的目标路径替换为该实例路径。
- 全局与 agent 级别的 `sandbox.embedded_files` 会合并（追加），每条包含 `source`（相对路径从配置文件所在目录解析）和 `target`，在实例就绪后通过 base64 写入目标路径。
- `container.mounts` 仍只属于 Docker。

### 产物持久化与挂载

结果、runner 日志和 Harbor trial 产物统一保存在 `/sandbox-data/results/<job-id>/<session-id>/`，实例删除后仍保留。`result_artifact_root` 只允许这个路径或表示默认值的空值，临时目录和其他根目录会被拒绝。已有的结果挂载不会重复添加；显式声明 `readOnly: true` 的结果挂载会在配置加载时报错。

项目中的 `results` 目录必须允许目标 Sandbox 按实际 UID 映射写入。`readOnly: false` 只开启读写挂载，不能绕过 AFS 权限，Sysbox 尤其需要检查。分配实例时会在挂载结果目录中创建、写入并删除探测文件；失败直接终止分配，不回退到 `/tmp`。

## 启动

```bash
python launcher.py \
  --mode sandbox \
  --sandbox-config configs/config.sandbox.example.yaml \
  --agent-config env/geo3k/geo3k_config.yaml \
  --agent-start-config env/geo3k/geo3k_start.yaml \
  --gateway-base-url http://YOUR_GATEWAY_HOST:8000/v1/sessions \
  --llm-model geo3k_model \
  --enable-evaluation \
  --job-id geo3k-sandbox-smoke \
  --pool-size 1 \
  --max-workers 1 \
  --max-steps 10
```

`--pool-size` 决定 Safactory 同时持有的 Sandbox Instance 数量。Worker 会使用已就绪的 lease，同时继续准备其余实例；项目配额必须不小于该并发量。`create_timeout_s` 限制创建、等待 running 和连接 execd 的总时长，`bootstrap_timeout_s` 限制 runner 安装与写入探测（默认 120 秒），`cancel_timeout_s` 限制命令中断等待（默认 10 秒）。Refill 受 `--container-refill-timeout-s` 限制；超时会取消并回收分配，将预留行放回重试队列。Rollout 长命令使用 `command_timeout_s`，取消时会中断远端执行。

## Evaluation

Rule evaluator 不需要额外的 Sandbox 设置。Gateway session 关闭后，rule evaluator 会收到 rollout 结果和已经落盘的轨迹。

## 生命周期限制

- DeepEnv Sandbox System 不支持 pause，因此 Safactory 不调用 pause。
- `lifecycle_minutes` 应覆盖 rollout、trajectory flush 和 evaluation 的总时长。
- `cleanup_on_finish: false` 可用于调试，但会保留实例并占用配额。
