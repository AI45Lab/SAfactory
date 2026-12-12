import asyncio
from importlib import import_module
import inspect
import json
import logging
import os
import time
import uuid
import base64
import tempfile
from dataclasses import replace
from functools import cached_property
from typing import List, Dict, Optional, Any, Set
from datetime import date

from core.data_manager.cloud_delete_guard import CloudDeleteGuard
from core.data_manager.contracts import EnvironmentQuery, SessionStepQuery
from core.data_manager.strategy.base_strategy import StorageStrategy
from core.perf_trace import PerfTrace
from core.runtime_metadata import SAFACTORY_INTERNAL_ENV_KEY, session_sub_job_id

log = logging.getLogger("cloud_strategy")

WTGatewayClient = None
GatewayConfig = None
EnvConfigManager = None
LandingRecord = None
generate_deterministic_id = None
S3Uploader = None
S3Downloader = None

_WT_SDK_IMPORT_ERROR = (
    "Cloud storage requires the optional private dependency "
    "wt-data-platform-sdk, which provides the wt_sdk package. "
    "Install the cloud dependency after configuring repository credentials "
    "or run with --storage-type sqlite to avoid this dependency."
)


def _load_wt_sdk() -> None:
    """Load wt_sdk only when cloud storage is actually used."""
    global WTGatewayClient
    global GatewayConfig
    global EnvConfigManager
    global LandingRecord
    global generate_deterministic_id
    global S3Uploader
    global S3Downloader

    if all(
        symbol is not None
        for symbol in (
            WTGatewayClient,
            GatewayConfig,
            EnvConfigManager,
            LandingRecord,
            generate_deterministic_id,
            S3Uploader,
            S3Downloader,
        )
    ):
        return

    if WTGatewayClient is not None and EnvConfigManager is not None:
        _install_mock_wt_sdk_fallbacks()
        if all(
            symbol is not None
            for symbol in (
                WTGatewayClient,
                GatewayConfig,
                EnvConfigManager,
                LandingRecord,
                generate_deterministic_id,
                S3Uploader,
                S3Downloader,
            )
        ):
            return

    try:
        wt_sdk = import_module("wt_sdk")
        wt_sdk_models = import_module("wt_sdk.models")
        wt_sdk_utils = import_module("wt_sdk.utils")
    except ModuleNotFoundError as exc:
        raise RuntimeError(_WT_SDK_IMPORT_ERROR) from exc

    try:
        probe = wt_sdk_models.LandingRecord(
            dataset_type="RL",
            id="__json_schema_check__",
            job_id="__gpfs_schema_check__",
            created_at=0,
            messages="[]",
            response="{}",
            meta_json="{}",
        )
        if probe.sub_job_id != probe.job_id:
            raise ValueError("LandingRecord must derive sub_job_id from job_id")
    except Exception as exc:
        raise RuntimeError(
            "Installed wt_sdk uses the legacy LandingRecord schema. "
            "Cloud storage requires GPFS routing and a default sub_job_id; "
            "reinstall requirements-cloud.txt with --upgrade --force-reinstall. "
            f"Loaded wt_sdk version={getattr(wt_sdk, '__version__', 'unknown')} "
            f"from {getattr(wt_sdk, '__file__', 'unknown')}"
        ) from exc

    WTGatewayClient = WTGatewayClient or wt_sdk.WTGatewayClient
    GatewayConfig = GatewayConfig or wt_sdk.GatewayConfig
    EnvConfigManager = EnvConfigManager or wt_sdk.EnvConfigManager
    LandingRecord = LandingRecord or wt_sdk_models.LandingRecord
    generate_deterministic_id = generate_deterministic_id or wt_sdk_utils.generate_deterministic_id
    S3Uploader = S3Uploader or wt_sdk_utils.S3Uploader
    S3Downloader = S3Downloader or wt_sdk_utils.S3Downloader


def _install_mock_wt_sdk_fallbacks() -> None:
    """Provide tiny SDK-like objects for tests that monkeypatch cloud clients."""
    global GatewayConfig
    global LandingRecord
    global generate_deterministic_id
    global S3Uploader
    global S3Downloader

    class _Model:
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                self.__dict__[key] = value

        def __getattr__(self, _name: str) -> Any:
            return None

        def model_dump(self) -> Dict[str, Any]:
            return dict(self.__dict__)

    class _TableConfig:
        def __init__(
            self,
            landing_db_uri: str = "",
            landing_table: str = "",
            profile: Optional[str] = None,
        ):
            raw_profile = str(
                profile or os.environ.get("WT_SDK_PROFILE") or "test"
            ).strip().lower()
            self.profile = (
                "production"
                if raw_profile in {"prod", "production"}
                else "test"
            )
            self.landing_db_uri = landing_db_uri
            self.serving_db_uri = ""
            self.landing_table = landing_table or (
                "wt_landing"
                if self.profile == "production"
                else "landing_test"
            )
            self.serving_table = "wt_serving" if self.profile == "production" else "serving_test"

    class _S3Config:
        def to_storage_options(self) -> Dict[str, Any]:
            return {}

    class _GatewayConfig:
        def __init__(self, tables: Any = None, **_kwargs):
            self.tables = tables or _TableConfig()
            self.s3 = _S3Config()

    def _deterministic_id(value: Dict[str, Any]) -> str:
        payload = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
        return str(uuid.uuid5(uuid.NAMESPACE_URL, payload))

    class _S3Uploader:
        def upload_file(self, file_path: str, key: str) -> str:
            return f"s3://mock/{key}"

    class _S3Downloader:
        def download_file(self, image_path: str, local_path: str) -> None:
            raise RuntimeError(f"Mock S3Downloader cannot download {image_path!r}")

    GatewayConfig = GatewayConfig or _GatewayConfig
    LandingRecord = LandingRecord or _Model
    generate_deterministic_id = generate_deterministic_id or _deterministic_id
    S3Uploader = S3Uploader or _S3Uploader
    S3Downloader = S3Downloader or _S3Downloader


CLOUD_DATASET_TYPE = "RL"
GATEWAY_METRIC_FIELDS = (
    "retry_count",
    "request_bytes",
    "response_bytes",
    "ttft_ms",
    "output_chunk_count",
    "output_bytes",
    "upstream_latency_ms",
    "gateway_overhead_ms",
    "total_latency_ms",
)
TOKEN_INFO_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")


def _json_value(value: Any, default: Any) -> Any:
    """Accept SDK JSON strings and already-deserialized Python values."""
    if value is None:
        return default
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except Exception:
            return default
    return default


def _escape_sql_literal(value: str) -> str:
    return value.replace("'", "''")


def _meta_json_object(meta_json: Any) -> Dict[str, Any]:
    """Return canonical metadata and flatten records written by the legacy schema."""
    meta = _json_value(meta_json, {})
    if not isinstance(meta, dict):
        return {}
    meta = dict(meta)
    legacy_state = _json_value(meta.pop("env_state", None), {})
    if isinstance(legacy_state, dict):
        legacy_state.update(meta)
        return legacy_state
    return meta


def _landing_json(value: Any) -> Optional[str]:
    return None if value is None else json.dumps(value, ensure_ascii=False, default=str)


def _pop_metrics(metadata: Dict[str, Any], fields: tuple[str, ...]) -> Dict[str, Any]:
    metrics = {}
    for field in fields:
        value = metadata.pop(field, None)
        if value is not None:
            metrics[field] = value
    return metrics


def _response_text(value: Any) -> str:
    """Extract training text without discarding non-text model output."""
    if value is None:
        return ""
    if isinstance(value, str):
        parsed = _json_value(value, None)
        if parsed is None:
            return value
        value = parsed

    def extract_text(payload: Any) -> str:
        if isinstance(payload, str):
            return payload
        if isinstance(payload, list):
            return "".join(extract_text(item) for item in payload)
        if not isinstance(payload, dict):
            return ""

        content = payload.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            chunks = []
            for item in content:
                if isinstance(item, str):
                    chunks.append(item)
                elif isinstance(item, dict):
                    text = item.get("text")
                    if not isinstance(text, str):
                        text = item.get("content")
                    if isinstance(text, str):
                        chunks.append(text)
            return "".join(chunks)

        output = payload.get("output")
        if isinstance(output, (dict, list)):
            return extract_text(output)
        choices = payload.get("choices")
        if isinstance(choices, list):
            return "".join(
                extract_text(choice.get("message"))
                for choice in choices
                if isinstance(choice, dict)
            )
        for key in ("output_text", "text"):
            text = payload.get(key)
            if isinstance(text, str):
                return text
        return ""

    text = extract_text(value)
    if text:
        return text
    if isinstance(value, dict) and value.get("content") == "":
        has_non_text_output = any(
            item not in (None, "", [], {})
            for key, item in value.items()
            if key not in {"role", "content", "name"}
        )
        if not has_non_text_output:
            return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, default=str)
    return str(value)




class CloudStrategy(StorageStrategy):
    """
    Cloud DAO for environment config rows and LandingTable session-step rows.

    Callers provide complete logical rows. Message content, including inline
    image data, is persisted without image-specific preprocessing.
    """

    def __init__(
        self,
        job_id: str,
        db_url: Optional[str] = None,
        enable_buffer: bool = False,
        buffer_size: int = 1,
        flush_interval: float = 1.0,
        landing_table: Optional[str] = None,
        env_config_table: Optional[str] = None,
        dldb_model: Optional[str] = None,
        enable_dldb_timing_logs: bool = False,
        dldb_metrics_log_path: Optional[str] = None,
        confirm_cloud_delete_job_id: str = "",
        confirm_production: bool = False,
    ):
        self.db_url = str(db_url or "").strip()
        self.profile: Optional[str] = None
        self.job_id = job_id
        self.initialized = False
        self.landing_table = str(landing_table or "").strip() or None
        self.env_config_table = str(env_config_table or "").strip() or None
        self.dldb_model = dldb_model
        self.enable_dldb_timing_logs = enable_dldb_timing_logs
        self.dldb_metrics_log_path = dldb_metrics_log_path
        self.confirm_cloud_delete_job_id = str(confirm_cloud_delete_job_id or "").strip()
        self.confirm_production = bool(confirm_production)

        self._client_config: Any = None
        self.env_manager: Any = None
        self.s3_uploader: Any = None

        self._enable_buffer = enable_buffer
        self._buffer_size = buffer_size
        self._flush_interval = flush_interval
        self._record_buffer: List[Any] = []
        self._buffer_lock = asyncio.Lock()
        self._flush_lock = asyncio.Lock()
        self._flush_task: Optional[asyncio.Task] = None
        self._running = False
        self._background_tasks: Set[asyncio.Task] = set()
        self._stats = {
            "total_create_buffered": 0,
            "total_create_flushed": 0,
            "flush_count": 0,
        }

        # In-memory caches
        self._env_configs: Dict[str, Dict] = {}
        self._registered_shards: dict[str, tuple[str, ...]] = {}
        self._record_job_ids: Dict[str, Optional[str]] = {}
        self._record_session_ids: Dict[str, str] = {}

    @cached_property
    def client(self):
        """Open the landing client on first use, after split env registration."""
        return WTGatewayClient(self._client_config)

    async def init(self):
        """Initialize cloud clients"""
        if self.initialized:
            return

        db_uris = {
            name: os.getenv(name, "").strip()
            for name in (
                "WT_SDK_LANDING_DB_URI",
                "WT_SDK_SERVING_DB_URI",
                "WT_SDK_ENV_CONFIG_DB_URI",
            )
        }
        missing = [name for name, uri in db_uris.items() if not uri]
        if missing:
            raise RuntimeError(
                "Cloud storage requires a non-empty value for "
                + ", ".join(missing)
            )

        os.environ.setdefault("AWS_EC2_METADATA_DISABLED", "true")
        _load_wt_sdk()

        # Configure landing now; the launcher registers environments before its first landing read.
        config = GatewayConfig(
            dldb_model=self.dldb_model,
            enable_dldb_timing_logs=self.enable_dldb_timing_logs,
            dldb_metrics_log_path=self.dldb_metrics_log_path,
        )
        # Existing callers may explicitly override Landing only.
        config.tables.landing_db_uri = self.db_url or db_uris["WT_SDK_LANDING_DB_URI"]
        config.tables.serving_db_uri = db_uris["WT_SDK_SERVING_DB_URI"]
        if self.landing_table:
            config.tables.landing_table = self.landing_table
        self.landing_table = config.tables.landing_table
        self.db_url = config.tables.landing_db_uri
        self.profile = config.tables.profile

        self._client_config = config

        # EnvConfigManager resolves storage options for the configured URI.
        try:
            self.env_manager = EnvConfigManager(
                table_name=self.env_config_table,
                db_uri=db_uris["WT_SDK_ENV_CONFIG_DB_URI"],
                dldb_model=self.dldb_model,
                enable_dldb_timing_logs=self.enable_dldb_timing_logs,
                dldb_metrics_log_path=self.dldb_metrics_log_path,
                profile=self.profile,
            )
            self.env_config_table = self.env_manager.table_name
            log.debug(
                "CloudStrategy env_config=%s/%s profile=%s",
                self.env_manager.db_uri,
                self.env_config_table,
                self.profile,
            )
        except Exception as e:
            log.error(f"Failed to initialize EnvConfigManager: {e}")
            raise
        
        # Initialize S3Uploader
        try:
            self.s3_uploader = S3Uploader()
        except Exception as e:
            log.warning(f"Failed to initialize S3Uploader: {e}")
            self.s3_uploader = None

        self.initialized = True

        if self._enable_buffer and not self._running:
            self._running = True
            self._flush_task = asyncio.create_task(self._periodic_flush())
            log.debug(
                "Cloud buffer started: buffer_size=%d flush_interval=%.2fs",
                self._buffer_size,
                self._flush_interval,
            )

    async def _timed_db_call(
        self,
        sdk_operation: str,
        func: Any,
        *args: Any,
        trace_context: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Any:
        """Run one synchronous DB SDK call in a thread and log its client-side latency."""
        trace = PerfTrace(
            "cloud_strategy.db_sdk_call",
            logger=log,
            context={
                "operation": "db_read" if sdk_operation.startswith("filter") else "db_write",
                "sdk_operation": sdk_operation,
                "table": self.landing_table,
                **(trace_context or {}),
            },
        )
        try:
            with trace.span("db_sdk.call"):
                result = await asyncio.to_thread(func, *args, **kwargs)
            trace.emit_summary(status="success")
            return result
        except asyncio.CancelledError:
            trace.emit_summary(status="cancelled")
            raise
        except Exception as exc:
            trace.emit_summary(status="failed", error_type=type(exc).__name__, error=str(exc))
            raise

    async def add_environment(
        self,
        job_id: str,
        env_name: str,
        env_params: Dict,
        image: str = "",
        group_id: str = ""
    ) -> str:
        """Register the environment before exposing it in the local cache."""
        await self.init()
        
        env_id = str(uuid.uuid4())
        
        config_dict = {
            "job_id": job_id,
            "env_id": env_id,
            "env_name": env_name,
            "env_params": env_params,
            "image": image,
            "group_id": group_id,
            "created_at": int(time.time()),
        }
        
        await asyncio.to_thread(self.env_manager.save_config, config_dict)
        self._env_configs[env_id] = config_dict

        return env_id

    async def get_all_environments(self, job_id: Optional[str] = None) -> List[Dict]:
        """Get all environments from the config store."""
        return await self.list_environment_rows(EnvironmentQuery(job_id=job_id))

    async def get_sub_job_ids(self, job_id: str) -> Optional[List[str]]:
        """Read the current SDK registration, including on creator recovery."""
        await self.init()
        registered = await asyncio.to_thread(self.env_manager.get_sub_job_ids, job_id)
        previous = self._registered_shards.get(job_id)
        if previous and list(previous) != registered:
            raise ValueError(f"shard registration changed for {job_id!r}")
        self._registered_shards[job_id] = tuple(registered or ())
        return registered

    async def assert_landing_empty(self, job_id: str, sub_job_ids: List[str]) -> None:
        """Check proposed buckets without priming the runtime client's pre-registration cache."""
        await self.init()
        if not job_id or not sub_job_ids or any(s != job_id and not s.startswith(job_id + "#") for s in sub_job_ids):
            raise ValueError("a landing preflight requires a parent and its proposed buckets")
        buckets = ", ".join(f"'{_escape_sql_literal(shard)}'" for shard in sub_job_ids)
        scope = f"job_id = '{_escape_sql_literal(job_id)}' AND sub_job_id IN ({buckets})"

        def probe():
            with WTGatewayClient(self._client_config) as reader:
                return reader.query_data(filter_query=scope, columns=["id"], limit=1, checkout_latest=True)

        if await asyncio.to_thread(probe):
            raise RuntimeError(f"landing rows already exist before shard registration: {job_id}")

    async def get_environment_by_env_id(self, env_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve one environment config from cache or cloud EnvConfigManager."""
        await self.init()

        cached = self._env_configs.get(env_id)
        if cached is not None:
            return dict(cached)

        if self.env_manager is None:
            return None

        query = f"env_id = '{_escape_sql_literal(env_id)}'"
        try:
            rows = await asyncio.to_thread(
                self.env_manager.get_env_configs,
                limit=1,
                offset=0,
                filter_query=query,
                checkout_latest=True,
            )
        except Exception as e:
            log.warning("Failed to fetch cloud env config env_id=%s: %s", env_id, e)
            return None

        if not rows:
            return None

        config = self._normalize_env_config(rows[0])
        if not config.get("env_id"):
            return None

        self._env_configs[str(config["env_id"])] = config
        return dict(config)

    async def clear_environment_cache(self, env_ids: List[str], *, job_id: Optional[str] = None) -> int:
        """Clear cached environment configs without changing persisted state."""
        removed = 0
        for env_id in env_ids:
            if job_id is not None and self._env_configs.get(env_id, {}).get("job_id") != job_id:
                continue
            if self._env_configs.pop(env_id, None) is not None:
                removed += 1
        return removed

    async def clear_session_cache(self, session_ids: List[str], *, job_id: Optional[str] = None) -> int:
        """Forget inserted-record routing for these sessions, leaving cloud rows intact."""
        targets = set(session_ids)
        record_ids = [
            record_id
            for record_id, session_id in self._record_session_ids.items()
            if session_id in targets and (job_id is None or self._record_job_ids.get(record_id) == job_id)
        ]
        for record_id in record_ids:
            self._record_job_ids.pop(record_id, None)
            self._record_session_ids.pop(record_id, None)
        return len(record_ids)

    def _remember_record_job(self, record_id: str, job_id: str) -> None:
        # The SDK identifies rows by (job_id, id). An ID seen in two jobs
        # cannot safely route a later update without an explicit job.
        if self._record_job_ids.setdefault(record_id, job_id) != job_id:
            self._record_job_ids[record_id] = None

    async def list_environment_rows(self, query: EnvironmentQuery) -> List[Dict[str, Any]]:
        """Read environment rows from the authoritative config store."""
        await self.init()
        filter_query = self._environment_filter_query(query)
        page_size = max(100, query.limit or 1000)
        effective_offset = max(0, query.offset)
        normalized: List[Dict[str, Any]] = []
        scanned = 0
        while True:
            page = await asyncio.to_thread(
                self.env_manager.get_env_configs,
                limit=page_size,
                offset=effective_offset + scanned,
                filter_query=filter_query,
                checkout_latest=True,
            )
            if not page:
                break
            for config in page:
                row = self._normalize_env_config(config)
                if row.get("id") is None:
                    raise RuntimeError(
                        "cloud environment pagination requires EnvConfigManager "
                        "to return the physical id column"
                    )
                env_id = str(row.get("env_id") or "")
                if env_id:
                    self._env_configs[env_id] = row
                normalized.append(row)
                if query.limit is not None and len(normalized) >= query.limit:
                    return normalized
            scanned += len(page)
            if len(page) < page_size:
                break
        return normalized

    async def list_environment_refs(self, query: EnvironmentQuery) -> List[Dict[str, Any]]:
        """Read resume identity fields without populating the full config cache."""
        await self.init()
        # wt_sdk v0.6.2 get_env_configs materializes every column before it
        # paginates. Use its projection-capable query boundary for resume.
        filter_table = getattr(self.env_manager, "_filter_table", None)
        if not callable(filter_table):
            raise RuntimeError(
                "Cloud resume requires the projection-capable EnvConfigManager "
                "provided by wt-data-platform-sdk>=0.6.2"
            )
        kwargs: Dict[str, Any] = {
            "query": self._environment_filter_query(query),
            "limit": query.limit if not query.after_id and not query.offset else None,
            "columns": ["id", "env_id", "env_name"],
        }
        if "checkout_latest" in inspect.signature(filter_table).parameters:
            kwargs["checkout_latest"] = True
        result = await asyncio.to_thread(filter_table, **kwargs)
        rows = result.to_dict(orient="records") if hasattr(result, "to_dict") else result
        refs: List[Dict[str, Any]] = []
        for config in rows or []:
            row = dict(config)
            if row.get("id") is None:
                raise RuntimeError(
                    "cloud environment pagination requires EnvConfigManager "
                    "to return the physical id column"
                )
            refs.append({
                "id": row["id"],
                "env_id": row.get("env_id"),
                "env_name": row.get("env_name"),
            })
        refs.sort(key=lambda row: int(row["id"]))
        if query.offset:
            refs = refs[query.offset:]
        if query.limit is not None:
            refs = refs[:query.limit]
        return refs

    @staticmethod
    def _environment_filter_query(query: EnvironmentQuery) -> str:
        clauses = []
        if query.job_id:
            clauses.append(f"job_id = '{_escape_sql_literal(query.job_id)}'")
        if query.env_id:
            clauses.append(f"env_id = '{_escape_sql_literal(query.env_id)}'")
        if query.group_id is not None:
            clauses.append(f"group_id = '{_escape_sql_literal(query.group_id)}'")
        if query.after_id:
            clauses.append(f"id > {int(query.after_id)}")
        if query.finished is not None:
            clauses.append(f"finished = {str(query.finished).lower()}")
        return " AND ".join(clauses)

    async def insert_environment_rows(self, rows: List[Dict[str, Any]]) -> List[str]:
        await self.init()
        if not rows:
            return []
        configs = []
        env_ids = []
        for row in rows:
            env_id = str(row.get("env_id") or uuid.uuid4())
            env_ids.append(env_id)
            config = {
                "job_id": str(row.get("job_id") or self.job_id),
                "env_id": env_id,
                "env_name": str(row.get("env_name") or ""),
                "env_params": dict(row.get("env_params") or {}),
                "image": str(row.get("image") or ""),
                "group_id": str(row.get("group_id") or ""),
                "finished": bool(row.get("finished", False)),
                "created_at": int(row.get("created_at") or time.time()),
            }
            shards = row.get("sub_job_ids")
            assigned = session_sub_job_id(config["env_params"])
            if shards is not None or assigned is not None:
                if not isinstance(shards, list) or not assigned or assigned not in shards:
                    raise ValueError(f"invalid shard assignment for env {env_id!r}")
                config["sub_job_ids"] = shards
            configs.append(config)
        await asyncio.to_thread(self.env_manager.save_config, configs)
        for config in configs:
            job = config["job_id"]
            if config.get("sub_job_ids") and not self._registered_shards.get(job):
                self._registered_shards.pop(job, None)
        self._env_configs.update({row["env_id"]: row for row in configs})
        return env_ids

    async def list_environment_rows_by_ids(self, job_id: str, env_ids: List[str]) -> List[Dict[str, Any]]:
        """Read one resume batch, including rows closed by a concurrent group completion."""
        if not env_ids:
            return []
        if not job_id or not all(env_ids) or len(set(env_ids)) != len(env_ids):
            raise ValueError("expected a job and unique environment IDs")
        await self.init()
        quoted = ", ".join(f"'{_escape_sql_literal(sid)}'" for sid in env_ids)
        # One extra slot makes a duplicate row visible even on a full batch.
        page = await asyncio.to_thread(
            self.env_manager.get_env_configs,
            filter_query=f"job_id = '{_escape_sql_literal(job_id)}' AND env_id IN ({quoted})",
            limit=len(env_ids) + 1, offset=0, checkout_latest=True,
        )
        rows = {row["env_id"]: self._normalize_env_config(row) for row in page}
        if (len(page) != len(env_ids) or rows.keys() != set(env_ids)
                or any(r.get("job_id") != job_id or r.get("id") is None for r in page)):
            raise RuntimeError("missing, duplicate or invalid environment during split session recovery")
        self._env_configs.update(rows)
        return [rows[sid] for sid in env_ids]

    async def update_environment_owners(self, job_id: str, rows: List[Dict[str, Any]], owner: str) -> None:
        """Patch just env_params on existing unfinished rows in one native merge."""
        if not rows:
            return
        if not job_id or not owner or len({row["env_id"] for row in rows}) != len(rows):
            raise ValueError("expected a job, Gateway owner and unique environment IDs")
        await self.init()
        import pandas as pd

        patches = []
        for row in rows:
            params = row["env_params"]
            if (row["job_id"] != job_id or row["finished"] or not row["env_id"]
                    or not session_sub_job_id(params)):
                raise ValueError(f"invalid split environment for recovery: {row['env_id']}")
            binding = {**params[SAFACTORY_INTERNAL_ENV_KEY], "gateway_owner_id": owner}
            patches.append({
                "id": row["id"], "job_id": job_id, "env_id": row["env_id"], "finished": False,
                "env_params": json.dumps({**params, SAFACTORY_INTERNAL_ENV_KEY: binding}),
            })

        # SDK update_configs_batch groups only identical payloads. dldb's default
        # upsert deletes then appends, so explicitly request a matched-only merge.
        await asyncio.to_thread(
            self.env_manager.session.upsert, self.env_manager.table_name,
            ["id", "job_id", "env_id", "finished"], pd.DataFrame(patches),
            insert_missing=False, use_native_merge_insert=True,
        )
        for row in rows:
            self._env_configs.pop(row["env_id"], None)

    async def update_environment_rows(
        self,
        query: EnvironmentQuery,
        updates: Dict[str, Any],
    ) -> int:
        await self.init()
        allowed = {"env_name", "env_params", "image", "group_id", "finished", "is_successed"}
        unknown = set(updates) - allowed
        if unknown:
            raise ValueError(f"Unknown environment update fields: {sorted(unknown)}")
        if query.group_id is not None and "env_params" not in updates:
            updated = await asyncio.to_thread(
                self.env_manager.update_configs_where, self._environment_filter_query(query), updates
            )
            # The SDK returns a count, not env_ids. Drop the read cache once per
            # bulk write instead of scanning all cached rows for every group.
            self._env_configs.clear()
            return updated
        rows = await self.list_environment_rows(query)
        if "env_params" in updates:
            assignment = session_sub_job_id(updates["env_params"])
            if any(session_sub_job_id(row.get("env_params")) != assignment for row in rows):
                raise ValueError("an environment's sub_job_id cannot be changed after registration")
        updated = 0
        for row in rows:
            env_id = str(row.get("env_id") or "")
            if env_id and await asyncio.to_thread(self.env_manager.update_config, env_id, updates):
                if updates.get("finished") is True:
                    self._env_configs.pop(env_id, None)
                else:
                    cached = self._env_configs.setdefault(env_id, dict(row))
                    cached.update(updates)
                updated += 1
        return updated

    async def _preflight_destructive_delete(
        self,
        *,
        operation: str,
        job_id: str,
        landing_filter: str,
    ) -> int:
        guard = CloudDeleteGuard(
            client=self.client,
            db_uri=self.db_url,
            landing_table=str(self.landing_table or ""),
            profile=self.profile,
            confirmed_job_id=self.confirm_cloud_delete_job_id,
            confirm_production=self.confirm_production,
        )
        return await guard.preflight(
            operation=operation,
            job_id=job_id,
            landing_filter=landing_filter,
        )

    async def delete_session_step_rows(self, query: SessionStepQuery) -> int:
        await self.init()
        job_id = str(query.job_id or "").strip()
        clauses = [f"job_id = '{_escape_sql_literal(job_id)}'"] if job_id else []
        if query.sub_job_id is not None:
            if not job_id or not any((query.session_id, *query.session_ids, query.record_id, *query.record_ids)):
                raise ValueError("sharded session cleanup requires the parent and explicit session or record IDs")
            clauses.append(f"sub_job_id = '{_escape_sql_literal(query.sub_job_id)}'")
        if query.record_id or query.record_ids:
            record_ids = tuple(dict.fromkeys(
                item for item in (query.record_id,) + query.record_ids if item
            ))
            quoted = ", ".join(
                f"'{_escape_sql_literal(item)}'" for item in record_ids if item
            )
            clauses.append(f"id IN ({quoted})")
        else:
            session_ids = dict.fromkeys((*query.session_ids, query.session_id))
            quoted_sessions = ", ".join(f"'{_escape_sql_literal(item)}'" for item in session_ids if item)
            if quoted_sessions:
                clauses.append(f"session_id IN ({quoted_sessions})")
        if not clauses:
            raise ValueError("job_id or session_ids is required for cloud deletion")
        landing_filter = " AND ".join(clauses)
        selected = await self._preflight_destructive_delete(
            operation="delete_session_step_rows",
            job_id=job_id,
            landing_filter=landing_filter,
        )
        deleted = await self._delete_landing_rows(landing_filter, selected)
        if query.sub_job_id is not None:
            remaining = await asyncio.to_thread(
                self.client.query_data, filter_query=landing_filter,
                columns=["id"], limit=1, checkout_latest=True,
            )
            if remaining:
                raise RuntimeError(f"previous session rows remain in shard {query.sub_job_id!r}")
        return deleted

    async def _delete_landing_rows(self, landing_filter: str, selected: int) -> int:
        if not selected:
            return 0
        result = await asyncio.to_thread(self.client.delete_landing, landing_filter)
        deleted = (
            int(result)
            if isinstance(result, int) and not isinstance(result, bool)
            else selected
        )
        log.info(
            "Cloud landing delete completed: selected_rows=%d deleted_rows=%d filter=%s",
            selected,
            deleted,
            landing_filter,
        )
        return deleted

    async def delete_job_rows(self, job_id: str) -> None:
        await self.init()
        rows = await self.list_environment_rows(EnvironmentQuery(job_id=job_id))
        landing_filter = f"job_id = '{_escape_sql_literal(job_id)}'"
        await self._preflight_destructive_delete(
            operation="delete_job_rows",
            job_id=job_id,
            landing_filter=landing_filter,
        )
        await asyncio.to_thread(
            self.client.delete_landing,
            landing_filter,
        )
        for row in rows:
            env_id = str(row.get("env_id") or "")
            if env_id and not await asyncio.to_thread(self.env_manager.delete_config, env_id):
                raise RuntimeError(f"failed to delete cloud env config env_id={env_id}")
            self._env_configs.pop(env_id, None)

    async def _validate_landing_routes(self, rows: List[Dict[str, Any]]) -> None:
        for row in rows:
            job = str(row.get("job_id") or self.job_id)
            shard = row.get("sub_job_id")
            registered = self._registered_shards.get(job)
            cached_env = self._env_configs.get(row.get("session_id")) or {}
            split_hint = shard not in (None, job) or bool(cached_env.get("sub_job_ids"))
            if (not registered and split_hint) or (
                registered is None and self.env_manager is not None and not cached_env
            ):
                registered = await self.get_sub_job_ids(job)
            if not registered and shard in (None, job):
                continue
            if not registered or shard not in registered:
                raise ValueError(f"unregistered landing sub_job_id {shard!r} for {job!r}")
            session = row.get("session_id")
            if session:
                env = cached_env
                if not env or env.get("job_id") != job:
                    matches = await self.list_environment_rows(EnvironmentQuery(job_id=job, env_id=session, limit=2))
                    if len(matches) != 1:
                        raise ValueError(f"no unique registered environment for session {session!r}")
                    env = matches[0]
                if session_sub_job_id(env.get("env_params")) != shard:
                    raise ValueError(f"shard assignment mismatch for session {session!r}")

    def _landing_record_from_row(self, row: Dict[str, Any]) -> tuple[Any, str]:
        job_id = str(row.get("job_id") or self.job_id or "")
        if not job_id.strip():
            raise ValueError("job_id is required for a cloud landing record")
        split = row.get("sub_job_id") not in (None, job_id)
        if split:
            if not row.get("record_id") or row.get("created_at") is None:
                raise ValueError("a split landing event requires its original record_id and created_at")
            if not row.get("session_id") or row.get("env_id", row["session_id"]) != row["session_id"]:
                raise ValueError("a split landing event requires the registered env_id as session_id")
        record_id = str(row.get("record_id") or generate_deterministic_id({
            "job_id": job_id,
            "session_id": row.get("session_id"),
            "step_id": row.get("step_id"),
            "llm_model": row.get("llm_model"),
        }))
        meta_json = _meta_json_object(row.get("meta_json"))
        meta_json.setdefault("source", "AIEvoBox")
        if row.get("request") is not None:
            meta_json.setdefault("request", row["request"])
        dataset = meta_json.pop("dataset", None)
        gateway_metrics = _pop_metrics(meta_json, GATEWAY_METRIC_FIELDS)
        tokens_info = _pop_metrics(meta_json, TOKEN_INFO_FIELDS)
        for field in ("eval", "gateway_metrics", "tokens_info", "group_id", "job_name", "weight_version"):
            meta_json.pop(field, None)
        record = LandingRecord(
            dataset_type=str(row.get("dataset_type") or CLOUD_DATASET_TYPE),
            dt=row.get("dt") or (None if split else date.today().isoformat()),
            id=record_id,
            session_id=str(row.get("session_id") or ""),
            step_id=int(row.get("step_id") or 0),
            env_id=str(row.get("env_id") or row.get("session_id") or ""),
            job_id=job_id,
            job_name=job_id,
            **({"sub_job_id": row["sub_job_id"]} if split else {}),
            group_id=row.get("group_id") or None,
            weight_version=0,
            created_at=int(row["created_at"] if row.get("created_at") is not None else time.time()),
            step_reward=float(row.get("step_reward") or 0.0),
            reward=row.get("reward"),
            messages=self._messages_to_landing_value(row.get("messages", [])),
            response=self._response_to_landing_value(row.get("response", "")),
            chosen_trace=(
                row.get("chosen_trace")
                if row.get("chosen_trace") is None or isinstance(row.get("chosen_trace"), str)
                else json.dumps(row["chosen_trace"], ensure_ascii=False, default=str)
            ),
            rejected_trace=(
                row.get("rejected_trace")
                if row.get("rejected_trace") is None or isinstance(row.get("rejected_trace"), str)
                else json.dumps(row["rejected_trace"], ensure_ascii=False, default=str)
            ),
            ground_truth_answer=row.get("ground_truth_answer"),
            reference_answer=row.get("reference_answer"),
            agent_model=str(row.get("llm_model") or ""),
            env_name=str(row.get("env_name") or ""),
            is_terminal=bool(row.get("is_terminal", False)),
            is_truncated=bool(row.get("is_truncated", False)),
            is_session_completed=bool(row.get("is_session_completed", False)),
            is_trainable=bool(row.get("is_trainable", False)),
            eval=_landing_json(row.get("eval")),
            dataset=_landing_json(row.get("dataset", dataset)),
            gateway_metrics=_landing_json(row.get("gateway_metrics", gateway_metrics) or None),
            tokens_info=_landing_json(row.get("tokens_info", tokens_info) or None),
            meta_json=_landing_json(meta_json),
            tags=row.get("tags"),
            blob_manifest=row.get("blob_manifest") or [],
        )
        return record, record_id

    async def insert_session_step_rows(
        self,
        rows: List[Dict[str, Any]],
    ) -> List[str]:
        """Persist caller-constructed rows without applying lifecycle policy."""
        await self.init()
        if not rows:
            return []
        await self._validate_landing_routes(rows)
        append_records: List[Any] = []
        split_records: List[Any] = []
        record_ids: List[str] = []
        for row in rows:
            record, record_id = self._landing_record_from_row(row)
            record_ids.append(record_id)
            job_id = str(row.get("job_id") or self.job_id)
            if row.get("sub_job_id") not in (None, job_id):
                split_records.append(record)
            else:
                append_records.append(record)
            if job_id:
                self._remember_record_job(record_id, job_id)
                if row.get("session_id"):
                    self._record_session_ids[record_id] = str(row["session_id"])
        if split_records:
            # A successful return acknowledges durable writes for split sessions.
            # Never put replayable events in the append buffer.
            await self._upsert_complete_records(split_records)
        if append_records and self._enable_buffer:
            await self._buffer_records(append_records)
        elif append_records:
            await self._timed_db_call(
                "ingest_landing_batch",
                self.client.ingest_landing_batch,
                append_records,
                trace_context={"record_count": len(append_records)},
            )
        return record_ids

    async def upsert_session_step_rows(
        self,
        rows: List[Dict[str, Any]],
    ) -> List[str]:
        """Upsert complete landing rows using the SDK's native merge path."""
        await self.init()
        if not rows:
            return []
        if self._enable_buffer:
            await self._flush_records()

        await self._validate_landing_routes(rows)
        records: List[Any] = []
        record_ids: List[str] = []
        for row in rows:
            record, record_id = self._landing_record_from_row(row)
            records.append(record)
            record_ids.append(record_id)
            self._remember_record_job(record_id, str(row["job_id"]))

        await self._upsert_complete_records(records)
        return record_ids

    async def _upsert_complete_records(self, records: List[Any]) -> None:
        upsert = getattr(self.client, "upsert_landing_batch", None)
        if not callable(upsert):
            raise RuntimeError("Cloud session-step upsert requires wt-data-platform-sdk>=0.6.2")
        await self._timed_db_call(
            "upsert_landing_batch",
            upsert,
            records,
            match_columns=["job_id", "id"],
            trace_context={"record_count": len(records)},
        )

    async def patch_session_step_rows(
        self,
        rows: List[Dict[str, Any]],
    ) -> List[str]:
        """Patch existing landing rows without rewriting wide payload columns."""
        await self.init()
        if not rows:
            return []
        if self._enable_buffer:
            await self._flush_records()

        await self._validate_landing_routes(rows)
        batches: dict[frozenset[str], list[Any]] = {}
        record_ids: List[str] = []
        for row in rows:
            record_id = str(row["record_id"])
            job_id = str(row["job_id"])
            values: Dict[str, Any] = {
                "dataset_type": str(row.get("dataset_type") or CLOUD_DATASET_TYPE),
                "id": record_id,
                # Required by LandingRecord; SDK partial upsert excludes it.
                "created_at": 0,
                "job_id": job_id,
            }
            if row.get("sub_job_id") not in (None, job_id):
                values["sub_job_id"] = row["sub_job_id"]
            for field in (
                "step_reward",
                "reward",
                "is_terminal",
                "is_truncated",
                "is_session_completed",
            ):
                if field in row:
                    values[field] = row[field]
            if "eval" in row:
                values["eval"] = _landing_json(row["eval"])
            if "meta_json" in row:
                meta_json = _meta_json_object(row["meta_json"])
                values["meta_json"] = json.dumps(meta_json, ensure_ascii=False, default=str)
            batches.setdefault(frozenset(values), []).append(LandingRecord(**values))
            record_ids.append(record_id)
            self._remember_record_job(record_id, job_id)

        upsert = getattr(self.client, "upsert_landing_batch", None)
        if not callable(upsert):
            raise RuntimeError("Cloud session-step patch requires wt-data-platform-sdk>=0.6.3")
        for records in batches.values():
            await self._timed_db_call(
                "upsert_landing_batch", upsert, records,
                match_columns=["job_id", "id"], insert_missing=False,
                trace_context={"record_count": len(records), "partial": True},
            )
        return record_ids

    async def list_session_step_rows(
        self,
        query: SessionStepQuery,
    ) -> List[Dict[str, Any]]:
        await self.init()
        if self._enable_buffer:
            await self._flush_records()
        clauses: List[str] = []
        if query.job_id:
            clauses.append(f"job_id = '{_escape_sql_literal(query.job_id)}'")
        if query.sub_job_id is not None:
            clauses.append(f"sub_job_id = '{_escape_sql_literal(query.sub_job_id)}'")
        if query.session_id:
            clauses.append(f"session_id = '{_escape_sql_literal(query.session_id)}'")
        if query.session_ids:
            values = ", ".join(f"'{_escape_sql_literal(item)}'" for item in query.session_ids)
            clauses.append(f"session_id IN ({values})")
        if query.record_id:
            clauses.append(f"id = '{_escape_sql_literal(query.record_id)}'")
        if query.record_ids:
            values = ", ".join(f"'{_escape_sql_literal(item)}'" for item in query.record_ids)
            clauses.append(f"id IN ({values})")
        if query.step_id is not None:
            clauses.append(f"step_id = {int(query.step_id)}")
        if query.llm_model:
            clauses.append(f"agent_model = '{_escape_sql_literal(query.llm_model)}'")
        if query.is_terminal is not None:
            clauses.append(f"is_terminal = {str(bool(query.is_terminal))}")
        if query.is_trainable is not None:
            clauses.append(f"is_trainable = {str(bool(query.is_trainable))}")
        if not clauses:
            raise ValueError("cloud session-step query requires at least one filter")

        default_columns = [
            "dataset_type", "dt", "id", "session_id", "step_id", "env_id",
            "env_name", "agent_model", "job_id", "sub_job_id", "messages", "response",
            "chosen_trace", "rejected_trace", "ground_truth_answer",
            "reference_answer", "search_text", "step_reward", "reward", "meta_json",
            "tags", "blob_manifest", "is_terminal", "is_truncated",
            "is_session_completed", "is_trainable", "created_at", "group_id", "tokens_info",
        ]
        column_map = {
            "record_id": "id",
            "llm_model": "agent_model",
            "request": "meta_json",
        }
        columns = list(dict.fromkeys(
            column_map.get(column, column)
            for column in query.columns
        )) if query.columns else default_columns
        cloud_rows = await self._timed_db_call(
            "filter_landing",
            self.client.query_data,
            filter_query=" AND ".join(clauses),
            limit=query.limit if query.limit is not None else 10000,
            columns=columns,
            order_by="step_id" if query.latest_first else None,
            ascending=not query.latest_first,
            checkout_latest=query.checkout_latest,
            deserialize_json=True,
            trace_context={"job_id": query.job_id, "session_id": query.session_id},
        )
        rows: List[Dict[str, Any]] = []
        for cloud_row in cloud_rows or []:
            row = {key: cloud_row.get(key) for key in columns if key != "meta_json"}
            if "id" in row:
                row["record_id"] = row.get("id")
            if "agent_model" in row:
                row["llm_model"] = row.pop("agent_model")
            if "messages" in row:
                row["messages"] = _json_value(row.get("messages"), [])
            if "response" in row:
                row["response"] = _json_value(row.get("response"), row.get("response"))
            if "meta_json" in columns:
                meta_json = _meta_json_object(cloud_row.get("meta_json"))
                row["meta_json"] = meta_json
                row["request"] = meta_json.get("request")
            rows.append(row)
            if row.get("record_id") and row.get("job_id"):
                self._remember_record_job(str(row["record_id"]), str(row["job_id"]))
        rows.sort(key=lambda row: (
            int(row.get("step_id") or 0),
            str(row.get("created_at") or ""),
            str(row.get("record_id") or ""),
        ), reverse=query.latest_first)
        return rows

    async def update_session_step_rows(
        self,
        query: SessionStepQuery,
        updates: Dict[str, Any],
    ) -> int:
        await self.init()
        if self._enable_buffer:
            await self._flush_records()

        record_ids = tuple(dict.fromkeys(query.record_ids))
        if query.record_id:
            if record_ids and query.record_id not in record_ids:
                return 0
            record_ids = ()
        query = replace(query, record_ids=record_ids)
        ids_to_route = (query.record_id,) if query.record_id else record_ids
        if query.job_id or not ids_to_route:
            return await self._update_landing_rows(query, updates)

        # Resolve the entire batch before writing. A partially cached batch
        # must not turn into a cross-job update or a partially applied update.
        by_job: Dict[str, List[str]] = {}
        for record_id in ids_to_route:
            job_id = self._record_job_ids.get(record_id)
            if not job_id:
                raise ValueError(f"job_id is required for record {record_id!r} without a unique cached job")
            by_job.setdefault(job_id, []).append(record_id)
        updated = 0
        for job_id, ids in by_job.items():
            scoped = replace(query, job_id=job_id, record_ids=() if query.record_id else tuple(ids))
            updated += await self._update_landing_rows(scoped, updates)
        return updated

    async def _update_landing_rows(
        self, query: SessionStepQuery, updates: Dict[str, Any]
    ) -> int:
        clauses: List[str] = []
        if query.job_id:
            clauses.append(f"job_id = '{_escape_sql_literal(query.job_id)}'")
        if query.sub_job_id is not None:
            clauses.append(f"sub_job_id = '{_escape_sql_literal(query.sub_job_id)}'")
        if query.session_id:
            clauses.append(f"session_id = '{_escape_sql_literal(query.session_id)}'")
        if query.session_ids:
            values = ", ".join(f"'{_escape_sql_literal(item)}'" for item in query.session_ids)
            clauses.append(f"session_id IN ({values})")
        if query.record_id:
            clauses.append(f"id = '{_escape_sql_literal(query.record_id)}'")
        if query.record_ids:
            values = ", ".join(f"'{_escape_sql_literal(item)}'" for item in query.record_ids)
            clauses.append(f"id IN ({values})")
        if query.step_id is not None:
            clauses.append(f"step_id = {int(query.step_id)}")
        if query.llm_model:
            clauses.append(f"agent_model = '{_escape_sql_literal(query.llm_model)}'")
        if not clauses:
            raise ValueError("cloud session-step update requires at least one filter")
        filter_query = " AND ".join(clauses)
        normalized = self._normalize_session_step_updates_for_cloud(
            updates,
            filter_query=filter_query,
            job_id=query.job_id,
        )
        if not normalized:
            return 0
        await self._timed_db_call(
            "update_landing",
            self.client.update_landing,
            filter_query,
            normalized,
            trace_context={"job_id": query.job_id, "field_count": len(normalized)},
        )
        return len(query.record_ids) or int(bool(query.record_id)) or 1

    def _normalize_env_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        row = dict(config)
        if "image" not in row and "env_image" in row:
            row["image"] = row.get("env_image")
        env_params = row.get("env_params")
        if isinstance(env_params, str):
            try:
                parsed = json.loads(env_params)
                row["env_params"] = parsed if isinstance(parsed, dict) else {}
            except Exception:
                row["env_params"] = {}
        return row

    async def close(self) -> None:
        """Clean up cloud clients"""
        if self._enable_buffer:
            await self._stop_buffer()

        client = self.__dict__.pop("client", None)
        if client is not None and hasattr(client, "close"):
            client.close()

        if self.env_manager and hasattr(self.env_manager, 'close'):
            self.env_manager.close()

        self.initialized = False
        log.debug("Cloud strategy closed")
                
    @property
    def buffer_stats(self) -> Optional[dict]:
        """Get buffer statistics"""
        return self._stats if self._enable_buffer else None

    def _normalize_session_step_updates_for_cloud(
        self,
        updates: Dict[str, Any],
        *,
        filter_query: str,
        job_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not updates:
            return {}

        direct_field_map = {
            "session_id": "session_id",
            "step_id": "step_id",
            "env_id": "env_id",
            "env_name": "env_name",
            "group_id": "group_id",
            "llm_model": "agent_model",
            "step_reward": "step_reward",
            "reward": "reward",
            "total_reward": "reward",
            "is_terminal": "is_terminal",
            "is_truncated": "is_truncated",
            "truncated": "is_truncated",
            "is_session_completed": "is_session_completed",
            "is_trainable": "is_trainable",
        }
        blocked_fields = {"id", "created_at", "job_id", "sub_job_id", "source_updated_at", "serving_updated_at"}

        normalized: Dict[str, Any] = {}
        for field, value in updates.items():
            if field in blocked_fields:
                raise ValueError(f"SessionStep field cannot be updated in cloud mode: {field}")
            if field == "messages":
                normalized["messages"] = self._messages_to_landing_value(value)
            elif field == "response":
                normalized["response"] = self._response_to_landing_value(value)
            elif field == "request":
                continue
            elif field == "meta_json":
                normalized["meta_json"] = json.dumps(
                    _meta_json_object(value),
                    ensure_ascii=False,
                )
            elif field in direct_field_map:
                normalized[direct_field_map[field]] = value
            else:
                raise ValueError(f"Unknown SessionStep field for cloud update: {field}")

        if "request" in updates:
            if "meta_json" in normalized:
                meta_json = _meta_json_object(normalized["meta_json"])
            else:
                meta_json = self._load_existing_meta_json(
                    filter_query,
                    job_id=job_id,
                )
            meta_json["request"] = updates["request"]
            normalized["meta_json"] = json.dumps(meta_json, ensure_ascii=False)

        return normalized

    def _load_existing_meta_json(
        self,
        filter_query: str,
        *,
        job_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        meta_json: Dict[str, Any] = {"source": "AIEvoBox"}
        if not job_id:
            log.warning(
                "Loading landing meta_json without job_id; "
                "falling back to an all-bucket HASH query"
            )
        rows = self.client.query_data(
            filter_query=filter_query,
            limit=1,
            columns=["meta_json"],
            checkout_latest=True,
            deserialize_json=True,
        )

        if not rows:
            return meta_json

        raw_meta = rows[0].get("meta_json")
        if not raw_meta:
            return meta_json

        meta_json.update(_meta_json_object(raw_meta))

        return meta_json

    def _messages_to_landing_value(self, value: Any) -> Optional[str]:
        if value is None:
            return None
        if isinstance(value, str):
            parsed = _json_value(value, None)
            if not isinstance(parsed, (dict, list)):
                raise ValueError("messages JSON string must contain an object or array")
            return value
        if not isinstance(value, (dict, list)):
            raise ValueError("messages update must be an object, array, or JSON string")
        return json.dumps(value, ensure_ascii=False, default=str)

    def _response_to_landing_value(self, value: Any) -> Optional[str]:
        if value is None:
            return None
        if isinstance(value, str):
            parsed = _json_value(value, None)
            if isinstance(parsed, (dict, list)):
                return value
            value = {"role": "assistant", "content": value}
        elif not isinstance(value, (dict, list)):
            value = {"role": "assistant", "content": str(value)}
        return json.dumps(value, ensure_ascii=False, default=str)

    async def _buffer_records(self, records: List[Any]) -> None:
        should_flush = False

        async with self._buffer_lock:
            self._record_buffer.extend(records)
            self._stats["total_create_buffered"] += len(records)
            if len(self._record_buffer) >= self._buffer_size:
                should_flush = True

        if should_flush:
            self._create_flush_task(self._flush_records())

    def _create_flush_task(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def _periodic_flush(self) -> None:
        try:
            while self._running:
                await asyncio.sleep(self._flush_interval)
                await self._flush_records()
        except asyncio.CancelledError:
            raise

    async def _stop_buffer(self) -> None:
        self._running = False

        if self._flush_task:
            self._flush_task.cancel()
            try:
                await self._flush_task
            except asyncio.CancelledError:
                pass
            self._flush_task = None

        if self._background_tasks:
            await asyncio.gather(*self._background_tasks, return_exceptions=True)

        await self._flush_records()
        log.debug("Cloud buffer stopped: stats=%s", self._stats)

    async def _flush_records(self) -> int:
        async with self._flush_lock:
            async with self._buffer_lock:
                if not self._record_buffer:
                    return 0
                records = list(self._record_buffer)
                self._record_buffer.clear()

            try:
                await self._timed_db_call(
                    "ingest_landing_batch",
                    self.client.ingest_landing_batch,
                    records,
                    trace_context={"record_count": len(records), "buffer_flush": True},
                )
            except Exception as e:
                async with self._buffer_lock:
                    self._record_buffer = records + self._record_buffer
                log.error("Failed to flush %d cloud records: %s", len(records), e)
                raise

            self._stats["total_create_flushed"] += len(records)
            self._stats["flush_count"] += 1
            log.debug("Flushed %d cloud records", len(records))
            return len(records)
    
    async def fetch_done_steps_with_context(
        self,
        job_id: str,
        after_id: int = 0,
        limit: int = 100
    ) -> List[Dict]:
        """
        Fetch completed steps for training data collection.
        Uses cursor-based pagination.
        """
        await self.init()
        
        results = self.client.pull_data(
            dataset_type=CLOUD_DATASET_TYPE,
            cursor=after_id,
            checkout_latest=True,
            where_sql=(
                "job_id = '{}' AND is_terminal = True AND is_session_completed = True"
                .format(_escape_sql_literal(job_id))
            ),
            limit=limit,
            deserialize_json=True,
        )
        
        if results is None or len(results) == 0:
            log.debug("No completed cloud steps to fetch: result_count=%s", 0 if results is None else len(results))
            return []
        
        cursor = self.client.extract_cursor(results)
        
        rows = []
        for _, row in results.iterrows():
            meta = _meta_json_object(row.get("meta_json"))
            messages = _json_value(row.get("messages"), [])
            if not isinstance(messages, (dict, list)):
                messages = []
            response = _json_value(
                row.get("response"),
                row.get("response"),
            )
            rows.append(
                {
                    "step_pk": cursor,
                    "step_id": row["step_id"],
                    "env_name": row["env_name"],
                    "env_id": row["session_id"],
                    "meta_json": json.dumps(meta, ensure_ascii=False, default=str),
                    "prompt": self.normalize_messages(messages),
                    "request": meta.get("request"),
                    "response": _response_text(response),
                    "reward": row["reward"],
                    "step_reward": row["step_reward"],
                    "total_reward": row["reward"],
                    "session_id": row["session_id"],
                    "session_end_time": row["created_at"] if row["created_at"] else None,
                    "group_id": row.get("group_id"),
                    "truncated": row["is_truncated"],
                    "is_session_completed": row["is_session_completed"], 
                }
            )
        return rows
        
    async def get_max_step_id(self, job_id: str) -> int:
        """Get maximum primary key for pagination"""
        await self.init()
        
        last_cursor = self.client.get_max_created_at(
            where_sql=(
                "dataset_type = '{}' AND job_id = '{}' AND "
                "is_terminal = True AND is_session_completed = True"
                .format(CLOUD_DATASET_TYPE, _escape_sql_literal(job_id))
            ),
        )
        
        return last_cursor

    # --- Helpers ---
    def extract_image_path(self, item: dict) -> str | None:
        """
        Extract image path:
        1. Priority: item["image_url"]["url"]
        2. Otherwise, try s3:// or http(s):// within item["text"]
        """
        
        image_url = item.get("image_url")
        if isinstance(image_url, dict):
            url = image_url.get("url")
            if url:
                return url

        text = item.get("text")
        if isinstance(text, str) and text.startswith(("s3://", "http://", "https://")):
            return text

        return None
    
    def download_image_as_base64(self, image_path: str) -> tuple[str, str | None]:
        """
        Use S3Downloader to download the image and convert it to base64

        Returns:
            (base64_string, media_type)
        """
        _load_wt_sdk()
        downloader = S3Downloader()

        suffix = os.path.splitext(image_path)[1]
        if not suffix:
            suffix = ".bin"

        with tempfile.TemporaryDirectory() as tmpdir:
            local_path = os.path.join(tmpdir, f"image{suffix}")
            downloader.download_file(image_path, local_path)

            with open(local_path, "rb") as f:
                image_bytes = f.read()

        image_base64 = base64.b64encode(image_bytes).decode("utf-8")
        media_type = suffix[1:]
        return image_base64, media_type
    
    def remove_none_and_empty(self, obj: Any) -> Any:
        if isinstance(obj, dict):
            cleaned = {}
            for k, v in obj.items():
                v = self.remove_none_and_empty(v)
                if v is not None and v != [] and v != {}:
                    cleaned[k] = v
            return cleaned

        if isinstance(obj, list):
            return [self.remove_none_and_empty(x) for x in obj]

        return obj
    
    def normalize_messages(self, messages: Any) -> list:
        if isinstance(messages, dict):
            messages = [messages]
        elif not isinstance(messages, list):
            raise TypeError(f"Unsupported messages type: {type(messages)}")

        for msg in messages:
            content = msg.get("content")
            if not isinstance(content, list):
                continue

            for item in content:
                if not isinstance(item, dict):
                    continue

                if item.get("type") == "image_url":
                    image_path = self.extract_image_path(item)
                    if image_path:
                        if isinstance(image_path, str) and image_path.startswith("data:image/"):
                            continue
                        try:
                            image_base64, media_type = self.download_image_as_base64(image_path)
                            item.clear()
                            item["type"] = "image_url"
                            item["image_url"] = {
                                "url": f"data:image/{media_type};base64,{image_base64}"
                            }
                        except Exception as e:
                            item.clear()
                            item["type"] = "image_error"
                            item["error"] = str(e)
                            item["source"] = image_path

        messages = self.remove_none_and_empty(messages)
        return messages
