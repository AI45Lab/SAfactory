# Cloud (GPFS + S3) + LanceDB Storage

Safactory can optionally persist trajectory and environment data to the LanceDB-backed data platform through `wt-data-platform-sdk`. The current architecture uses **GPFS** for `landing` and `env-config` databases and **S3** for `serving`. SQLite remains the default local strategy; optional cloud dependencies are kept separately in `requirements-cloud.txt` (Python 3.10–3.12).

## Installation

Install the optional dependencies:

```bash
pip install -r requirements-cloud.txt
```

## Environment Variables and Three-Role URIs

Create a local `.env` file (do not commit credentials) with all three required database URIs. GPFS directories must be mounted **read/write at the exact same paths** inside containers:

```bash
# test or production (prod)
WT_SDK_PROFILE=test

# All three URIs must be non-empty; otherwise CloudStrategy.init() raises an error
WT_SDK_LANDING_DB_URI=/path/to/gpfs/landing_db
WT_SDK_SERVING_DB_URI=s3://YOUR_SERVING_DATABASE
WT_SDK_ENV_CONFIG_DB_URI=/path/to/gpfs/env_config_db

# S3 credentials (for serving URI setup and optional media upload/download)
WT_SDK_S3_ENDPOINT=https://YOUR_S3_ENDPOINT
WT_SDK_S3_ALLOW_HTTP=true
AWS_ACCESS_KEY_ID=YOUR_ACCESS_KEY
AWS_SECRET_ACCESS_KEY=YOUR_SECRET_KEY
AWS_EC2_METADATA_DISABLED=true
```

Load `.env` into the process environment before starting Gateway and Launcher:

```bash
set -a
source .env
set +a
```

## Enabling Cloud Mode and Default Tables

Set `storage_type: cloud` in the Gateway config (see `configs/config.gateway.example.yaml`) and launch `launcher.py` with `--storage-type cloud` (`--db-path` is ignored in cloud mode).

`WT_SDK_PROFILE` selects the default tables (explicit table names should normally be omitted from `storage_config`):

- `test`: selects `landing_test`, `serving_test`, and `env_test`.
- `production` / `prod`: selects `wt_landing`, `wt_serving`, and the production env-config table.

Safactory never queries or mutates serving tables (serving publication and withdrawal belong to the data platform), but `WT_SDK_SERVING_DB_URI` is still required by SDK initialization. Explicit `storage_config.landing_table` or `storage_config.env_config_table` overrides remain available, but should normally be omitted so `WT_SDK_PROFILE` stays authoritative.

See [AI45Lab/wt-data-platform-sdk](https://github.com/AI45Lab/wt-data-platform-sdk) for full SDK documentation. Legacy pure-S3 `WT_SDK_DB_URI` notes and old table names are archived in [Legacy S3 Cloud Storage Archive](../archive/cloud-storage-s3-legacy.md).
