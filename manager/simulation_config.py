from __future__ import annotations

import ipaddress
import logging
import math
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlsplit

import yaml

from core.http.gateway_urls import job_sessions_url

from .types import SimulationRunConfig

log = logging.getLogger("manager.simulation_config")

DEFAULT_SQLITE_DB_URL = "sqlite://env_trajs.db"
PROJECT_ROOT = Path(__file__).resolve().parent.parent

_RJOB_DEFAULT_CONFIG: Dict[str, Any] = {
    "cluster_entry": "",
    "namespace": "",
    "access_key": "",
    "secret_key": "",
    "verifyssl": True,
    "retries": 3,
    "charged_group": "",
    "poll_interval_s": 5.0,
    "starting_timeout_s": 0.0,
    "running_timeout_s": 0.0,
    "cleanup_on_finish": True,
    "gateway_base_url": "",
    "name_prefix": "safactory",
    "no_packaging": True,
    "auto_delete_duration": "",
    "keep_failed_jobs": False,
    "submit_concurrency": 0,
    "resume_cleanup_timeout_s": 120.0,
    "resume_cleanup_poll_interval_s": 1.0,
}

_SANDBOX_DEFAULT_CONFIG: Dict[str, Any] = {
    "domain": "deepenv.sandbox.pjlab.org.cn",
    "protocol": "http",
    "project": "",
    "project_env": "OPEN_SANDBOX_PROJECT",
    "api_key": "",
    "api_key_env": "OPEN_SANDBOX_API_KEY",
    "gateway_base_url": "",
    "command_port": 44772,
    "lifecycle_minutes": 120,
    "request_timeout_s": 60.0,
    "create_timeout_s": 600.0,
    "bootstrap_timeout_s": 120.0,
    "cancel_timeout_s": 10.0,
    "command_timeout_s": 720.0,
    "startup_concurrency": 8,
    "cleanup_on_finish": True,
    "use_server_proxy": True,
    "skip_health_check": False,
    "idle_entrypoint": ["tail", "-f", "/dev/null"],
    "poll_interval_s": 2.0,
    "result_artifact_root": "/sandbox-data/results",
    "resource": {},
    "extensions": {},
    "volumes": [],
    "network": {"allow": [], "deny": []},
    "metadata": {},
}

_SANDBOX_TIMEOUT_KEYS = (
    "request_timeout_s", "create_timeout_s", "bootstrap_timeout_s",
    "cancel_timeout_s", "command_timeout_s", "poll_interval_s",
)
_SANDBOX_BOOL_KEYS = ("cleanup_on_finish", "use_server_proxy", "skip_health_check")


def load_rjob_global_config(path: str) -> Dict[str, Any]:
    path = str(path or "").strip()
    if not path:
        return _normalize_rjob_config({})
    cfg_path = _resolve_config_path(path)
    cfg = load_yaml_file(str(cfg_path))
    return _normalize_rjob_config(_rjob_config_section(cfg))


def _resolve_config_path(path: str) -> Path:
    cfg_path = Path(path).expanduser()
    if cfg_path.is_absolute():
        return cfg_path

    cwd_path = (Path.cwd() / cfg_path).resolve(strict=False)
    if cwd_path.exists():
        return cwd_path

    project_path = (PROJECT_ROOT / cfg_path).resolve(strict=False)
    if project_path.exists():
        return project_path

    return cwd_path


def _rjob_config_section(cfg: Dict[str, Any]) -> Dict[str, Any]:
    cluster = cfg.get("cluster") if isinstance(cfg.get("cluster"), dict) else {}
    merged: Dict[str, Any] = {}
    if isinstance(cluster.get("rjob"), dict):
        merged.update(cluster.get("rjob") or {})
    if isinstance(cfg.get("rjob"), dict):
        merged.update(cfg.get("rjob") or {})
    for key in _RJOB_DEFAULT_CONFIG:
        if key in cfg and cfg.get(key) is not None:
            merged[key] = cfg.get(key)
    return merged


def _normalize_rjob_config(section: Dict[str, Any]) -> Dict[str, Any]:
    merged: Dict[str, Any] = dict(_RJOB_DEFAULT_CONFIG)
    if isinstance(section, dict):
        merged.update(section)

    for key in (
        "cluster_entry",
        "namespace",
        "access_key",
        "secret_key",
        "charged_group",
        "gateway_base_url",
        "name_prefix",
        "auto_delete_duration",
    ):
        merged[key] = str(merged.get(key) or "").strip()

    merged["verifyssl"] = _as_bool(merged.get("verifyssl"), default=True)
    merged["cleanup_on_finish"] = _as_bool(merged.get("cleanup_on_finish"), default=True)
    merged["no_packaging"] = _as_bool(merged.get("no_packaging"), default=True)
    merged["keep_failed_jobs"] = _as_bool(merged.get("keep_failed_jobs"), default=False)
    merged["retries"] = max(0, int(merged.get("retries") or 0))
    merged["poll_interval_s"] = max(0.1, float(merged.get("poll_interval_s") or 5.0))
    merged["starting_timeout_s"] = max(
        0.0,
        float(merged.get("starting_timeout_s") or 0.0),
    )
    merged["running_timeout_s"] = max(
        0.0,
        float(merged.get("running_timeout_s") or 0.0),
    )
    merged["resume_cleanup_timeout_s"] = max(
        1.0,
        float(merged.get("resume_cleanup_timeout_s") or 120.0),
    )
    merged["resume_cleanup_poll_interval_s"] = max(
        0.1,
        float(merged.get("resume_cleanup_poll_interval_s") or 1.0),
    )
    merged["submit_concurrency"] = max(0, int(merged.get("submit_concurrency") or 0))
    merged["name_prefix"] = merged["name_prefix"] or "safactory"
    return merged


def load_sandbox_global_config(path: str) -> Dict[str, Any]:
    path = str(path or "").strip()
    return _sandbox_config_section(load_yaml_file(str(_resolve_config_path(path)))) if path else {}


def _sandbox_config_section(cfg: Dict[str, Any]) -> Dict[str, Any]:
    cluster = cfg.get("cluster") if isinstance(cfg.get("cluster"), dict) else {}
    section: Dict[str, Any] = {}
    if isinstance(cluster.get("sandbox"), dict):
        section.update(cluster.get("sandbox") or {})
    if isinstance(cfg.get("sandbox"), dict):
        section.update(cfg.get("sandbox") or {})
    for key in ("network_policy", "networkPolicy"):
        if key in section:
            raise ValueError(f"sandbox.{key} is not supported; use global sandbox.network.allow/deny")
    if "network" in section:
        section["network"] = _normalize_sandbox_network(section["network"])
    return _canonicalize_sandbox_input(section)


def normalize_input_storage(value: Any) -> Dict[str, Any]:
    """Validate Launcher-side S3 configuration without reading credentials."""
    if value is None:
        return {}
    if not isinstance(value, Mapping) or set(value) - {
        "prepare_timeout_s", "max_concurrent_preparations", "s3_profiles",
    }:
        raise ValueError("input_storage must contain only prepare_timeout_s, max_concurrent_preparations and s3_profiles")
    prepare_timeout = value.get("prepare_timeout_s", 900.0)
    max_concurrent = value.get("max_concurrent_preparations", 4)
    if type(prepare_timeout) not in {int, float} or not 0 < prepare_timeout <= sys.float_info.max:
        raise ValueError("input_storage.prepare_timeout_s must be positive and finite")
    if type(max_concurrent) is not int or max_concurrent < 1:
        raise ValueError("input_storage.max_concurrent_preparations must be a positive integer")
    profiles = value.get("s3_profiles", {})
    if not isinstance(profiles, Mapping):
        raise ValueError("input_storage.s3_profiles must be a mapping")

    normalized = {}
    for name, profile in profiles.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            raise ValueError("input_storage.s3_profiles names must be non-empty identifiers")
        context = f"input_storage.s3_profiles.{name}"
        if not isinstance(profile, Mapping) or set(profile) - {
            "endpoint_url", "bucket", "prefix", "region_name", "addressing_style",
            "access_key_id_env", "secret_access_key_env", "session_token_env", "url_ttl_s",
        }:
            raise ValueError(f"{context} must contain only supported S3 profile settings")
        endpoint = profile.get("endpoint_url")
        try:
            parsed = urlsplit(endpoint) if isinstance(endpoint, str) else None
            valid_endpoint = (
                parsed and parsed.scheme in {"http", "https"} and parsed.hostname and parsed.port != 0
                and parsed.username is None and parsed.password is None and parsed.path in {"", "/"}
                and re.fullmatch(r"[a-z0-9._:-]+", parsed.hostname)
                and not re.search(r"[\s\\?#\x00-\x1f\x7f]", endpoint)
            )
        except ValueError:
            valid_endpoint = False
        if not valid_endpoint:
            raise ValueError(f"{context}.endpoint_url must be an HTTP or HTTPS origin without credentials")
        bucket = profile.get("bucket")
        if (not isinstance(bucket, str) or not re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", bucket)
                or ".." in bucket):
            raise ValueError(f"{context}.bucket must be a bucket name")
        prefix = profile.get("prefix")
        if (not isinstance(prefix, str) or not prefix or prefix != prefix.strip()
                or re.search(r"[\\\x00-\x1f\x7f]", prefix)
                or any(part in {"", ".", ".."} for part in prefix.split("/"))):
            raise ValueError(f"{context}.prefix must be a non-empty relative S3 prefix without traversal")
        region = profile.get("region_name", "us-east-1")
        if not isinstance(region, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", region):
            raise ValueError(f"{context}.region_name must be an S3 region name")
        if profile.get("addressing_style", "path") != "path":
            raise ValueError(f"{context}.addressing_style must be path to use the configured endpoint origin")
        ttl = profile.get("url_ttl_s", 1800)
        if type(ttl) is not int or not 1 <= ttl <= 604800:
            raise ValueError(f"{context}.url_ttl_s must be an integer between 1 and 604800")

        credentials = {}
        for key in ("access_key_id_env", "secret_access_key_env", "session_token_env"):
            name_in_env = profile.get(key, "")
            if key == "session_token_env" and name_in_env == "":
                continue
            if not isinstance(name_in_env, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name_in_env):
                raise ValueError(f"{context}.{key} must name an environment variable")
            if name_in_env in credentials.values():
                raise ValueError(f"{context} must use distinct environment variables for S3 credentials")
            credentials[key] = name_in_env
        normalized[name] = {
            "endpoint_url": endpoint.rstrip("/"), "bucket": bucket, "prefix": prefix, "region_name": region,
            "addressing_style": "path", "url_ttl_s": ttl, "session_token_env": "", **credentials,
        }

    return {
        "prepare_timeout_s": float(prepare_timeout),
        "max_concurrent_preparations": max_concurrent,
        "s3_profiles": normalized,
    } if normalized else {}


def _normalize_sandbox_network(value: Any) -> Dict[str, List[str]]:
    """Normalize global egress targets without resolving DNS or mutating input."""
    if not isinstance(value, Mapping) or set(value) - {"allow", "deny"}:
        raise ValueError("sandbox.network must be a mapping containing only allow and deny")
    result: Dict[str, List[str]] = {"allow": [], "deny": []}
    for action in result:
        targets = value.get(action, [])
        if not isinstance(targets, list):
            raise ValueError(f"sandbox.network.{action} must be a list of targets")
        for target in targets:
            if not isinstance(target, str) or not target.strip():
                raise ValueError(f"sandbox.network.{action} targets must be non-empty strings")
            target = target.strip()
            try:
                if "%" in target:
                    raise ValueError("scoped IP addresses are not supported")
                target = str(ipaddress.ip_network(target) if "/" in target else ipaddress.ip_address(target))
            except ValueError:
                wildcard = target.startswith("*.")
                domain = target[2:] if wildcard else target
                domain = domain.removesuffix(".").lower()
                labels = domain.split(".")
                if (
                    len(domain) > 253
                    or all(char in "0123456789." for char in domain)
                    or any(not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label) for label in labels)
                ):
                    raise ValueError(f"invalid sandbox.network.{action} target: {target!r}") from None
                target = ("*." if wildcard else "") + domain
            if target not in result[action]:
                result[action].append(target)
    return result


def _build_sandbox_network_policy(network: Mapping[str, Any]) -> Dict[str, Any]:
    """Always default-deny; never send the platform a deny-only rule list."""
    network = _normalize_sandbox_network(network)

    def covered(target: str, denied: str) -> bool:
        try:
            candidate, excluded = ipaddress.ip_network(target), ipaddress.ip_network(denied)
        except ValueError:
            return target == denied or (denied.startswith("*.") and target.endswith(denied[1:]))
        return candidate.version == excluded.version and candidate.subnet_of(excluded)

    allowed = [target for target in network["allow"] if not any(
        covered(target, denied) for denied in network["deny"]
    )]
    # A more-specific allow must not defeat a broader deny. If nothing remains,
    # omit redundant denies: this platform treats deny-only rules as a blacklist.
    rules = [
        {"action": action, "target": target}
        for action, targets in (("deny", network["deny"]), ("allow", allowed))
        for target in targets
    ] if allowed else []
    return {"defaultAction": "deny", "egress": rules}


def _canonicalize_sandbox_input(
    section: Dict[str, Any], *, context: str = "",
) -> Dict[str, Any]:
    """Validate input-only selectors and resolve aliases before merging scopes."""
    normalized = dict(section or {})
    if "input_storage" in normalized:
        raise ValueError(f"input_storage{context} must be configured at the top level of --sandbox-config")
    if "protected_execd" in normalized:
        raise ValueError(f"sandbox.protected_execd{context} is no longer supported; remove it")
    if "creation_mode" in normalized:
        raise ValueError(
            f"sandbox.creation_mode{context} is no longer supported; remove it: "
            "Sandbox instances are always created via the API"
        )
    for key in ("environment_id", "environmentId"):
        if key in normalized:
            raise ValueError(
                f"sandbox.{key}{context} is not supported: Sandbox mode creates instances directly "
                "via the API; configure project, image, and volumes instead"
            )
    for key, expected in (
        ("execution_mode", "execd_command"), ("lifecycle_policy", "per_episode"),
    ):
        if key in normalized:
            value = str(normalized[key] or expected).strip() or expected
            if value != expected:
                raise ValueError(f"sandbox.{key}{context} must be {expected}")
            normalized.pop(key)
    if "idle_entrypoint" not in normalized and "idle_command" in normalized:
        normalized["idle_entrypoint"] = normalized["idle_command"]
    normalized.pop("idle_command", None)
    if normalized.get("idle_entrypoint") is None:
        normalized.pop("idle_entrypoint", None)
    return normalized


def _normalize_sandbox_config(
    section: Dict[str, Any], *, agent_overrides: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Merge input scopes, then resolve and validate their effective configuration."""
    global_cfg = _canonicalize_sandbox_input(section)
    agent_cfg = _canonicalize_sandbox_input(agent_overrides or {})
    for key in ("network_policy", "networkPolicy"):
        if key in global_cfg:
            raise ValueError(f"sandbox.{key} is not supported; use global sandbox.network.allow/deny")
    for key in ("network", "network_policy", "networkPolicy"):
        if key in agent_cfg:
            raise ValueError(f"agent sandbox.{key} is not supported; network policy must be configured globally")
    merged = {**_SANDBOX_DEFAULT_CONFIG, **global_cfg, **agent_cfg}
    for key in ("env", "resource", "extensions", "metadata"):
        base, override = global_cfg.get(key) or {}, agent_cfg.get(key) or {}
        if not isinstance(base, dict) or not isinstance(override, dict):
            raise ValueError(f"sandbox.{key} must be a mapping")
        merged[key] = {**base, **override}
    merged["embedded_files"] = [
        *list(global_cfg.get("embedded_files") or []),
        *list(agent_cfg.get("embedded_files") or []),
    ]
    # Numeric zero retains its historical scope-dependent meaning: global zero
    # selects the default, while a supplied agent zero clamps to the minimum.
    for key, minimum, maximum in (
        ("command_port", 1, 65535), ("lifecycle_minutes", 3, 1440),
        ("startup_concurrency", 1, None),
    ):
        raw_value = agent_cfg.get(key)
        if raw_value is None:
            raw_value = global_cfg.get(key) or _SANDBOX_DEFAULT_CONFIG[key]
        value = max(minimum, int(raw_value))
        merged[key] = min(maximum, value) if maximum is not None else value
    for key in _SANDBOX_TIMEOUT_KEYS:
        minimum = 0.1 if key == "poll_interval_s" else 1.0
        raw_value = agent_cfg.get(key)
        if raw_value is None:
            raw_value = global_cfg.get(key) or _SANDBOX_DEFAULT_CONFIG[key]
        merged[key] = max(minimum, float(raw_value))
    for key in _SANDBOX_BOOL_KEYS:
        merged[key] = _as_bool(merged[key], default=bool(_SANDBOX_DEFAULT_CONFIG[key]))
    entrypoint = merged["idle_entrypoint"]
    if isinstance(entrypoint, str):
        entrypoint = entrypoint.strip()
    elif isinstance(entrypoint, (list, tuple)):
        entrypoint = [str(item) for item in entrypoint if str(item)]
    else:
        raise ValueError("sandbox.idle_entrypoint must be a string or list")
    merged["idle_entrypoint"] = entrypoint or list(_SANDBOX_DEFAULT_CONFIG["idle_entrypoint"])
    merged["result_artifact_root"] = str(
        merged.get("result_artifact_root") or _SANDBOX_DEFAULT_CONFIG["result_artifact_root"]
    ).strip()
    if merged["result_artifact_root"] != "/sandbox-data/results":
        raise ValueError("sandbox.result_artifact_root must be /sandbox-data/results for persistent results")
    raw_domain = str(merged.get("domain") or "").strip()
    raw_protocol = str(merged.get("protocol") or "").strip().lower().rstrip(":/")
    if "://" in raw_domain:
        parsed_domain = urlsplit(raw_domain)
        raw_protocol = parsed_domain.scheme.lower() or raw_protocol
        raw_domain = parsed_domain.netloc + parsed_domain.path
    elif raw_domain.startswith("//"):
        parsed_domain = urlsplit(f"{raw_protocol or 'http'}:{raw_domain}")
        raw_domain = parsed_domain.netloc + parsed_domain.path
    merged["domain"] = raw_domain.strip().rstrip("/")
    merged["protocol"] = raw_protocol or "http"
    for key in ("project", "project_env", "api_key", "api_key_env", "gateway_base_url"):
        merged[key] = str(merged.get(key) or "").strip()
    for key in ("api_key", "project"):
        if f"{key}_env" in agent_cfg and key not in agent_cfg:
            merged[key] = ""
    if not merged["project"] and merged["project_env"]:
        merged["project"] = str(os.getenv(merged["project_env"], "")).strip()
    if not merged["api_key"] and merged["api_key_env"]:
        merged["api_key"] = str(os.getenv(merged["api_key_env"], "")).strip()
    if merged["lifecycle_minutes"] * 60 < merged["command_timeout_s"] + 600:
        raise ValueError("sandbox.lifecycle_minutes must cover command_timeout_s plus 600 seconds")
    volumes = merged.get("volumes") or []
    if not isinstance(volumes, list) or any(not isinstance(volume, dict) for volume in volumes):
        raise ValueError("sandbox.volumes must be a list of mappings")
    # Explicit volumes disable the platform's implicit project root mount.
    # Preserve custom input mounts and always declare writable persistent output.
    volumes = [dict(volume) for volume in volumes] or [
        {"name": "project-default-afs", "mountPath": "/sandbox-data", "readOnly": False}
    ]
    results_mounts = []
    for volume in volumes:
        if "readOnly" in volume:
            volume["readOnly"] = _as_bool(volume["readOnly"], default=False)
        if str(volume.get("mountPath") or "").rstrip("/") == merged["result_artifact_root"].rstrip("/"):
            if volume.get("readOnly", False):
                raise ValueError("sandbox results volume must set readOnly: false")
            volume["readOnly"] = False
            results_mounts.append(volume)
    if len(results_mounts) > 1:
        raise ValueError("sandbox.volumes must not contain duplicate results mount paths")
    if not results_mounts:
        volumes.append({
            "name": "project-default-afs", "subPath": "results",
            "mountPath": merged["result_artifact_root"], "readOnly": False,
        })
    merged["volumes"] = volumes
    merged["network"] = _normalize_sandbox_network(global_cfg.get("network", {}))
    merged["domain"] = merged["domain"].rstrip("/")
    if merged["domain"].endswith("/v1"):
        merged["domain"] = merged["domain"][:-3].rstrip("/")
    if not merged["domain"]:
        raise ValueError("sandbox.domain is required")
    if merged["protocol"] not in {"http", "https"}:
        raise ValueError("sandbox.protocol must be http or https")
    return merged


def _as_bool(value: Any, *, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"1", "true", "yes", "y", "on"}:
            return True
        if text in {"0", "false", "no", "n", "off"}:
            return False
    return bool(value)


def load_simulation_run_config(args: Any) -> SimulationRunConfig:
    mode = str(args.mode or "docker").strip().lower()
    if mode not in {"docker", "rjob", "sandbox"}:
        raise ValueError(f"Unsupported simulation mode: {mode!r}")

    requested_job_id = str(args.job_id or "").strip()
    resume = bool(getattr(args, "resume", False))
    if resume and not requested_job_id:
        raise ValueError("--resume requires an explicit --job-id")
    resume_clean_files_root = str(
        getattr(args, "resume_clean_files_root", "") or ""
    ).strip()
    if resume and mode == "rjob":
        if not resume_clean_files_root:
            raise ValueError(
                "RJob --resume requires --resume-clean-files-root"
            )
        root = Path(resume_clean_files_root).expanduser().resolve(strict=False)
        if root.parent == root:
            raise ValueError("--resume-clean-files-root must not be the filesystem root")
        if not root.is_dir():
            raise ValueError(
                "--resume-clean-files-root must be an existing directory: "
                f"{root}"
            )
        resume_clean_files_root = str(root)

    rjob_section = (
        load_rjob_global_config(str(getattr(args, "rjob_config", "") or ""))
        if mode == "rjob"
        else _normalize_rjob_config({})
    )
    sandbox_path = str(getattr(args, "sandbox_config", "") or "").strip()
    sandbox_yaml = load_yaml_file(str(_resolve_config_path(sandbox_path))) if mode == "sandbox" and sandbox_path else {}
    sandbox_section = _sandbox_config_section(sandbox_yaml)
    input_storage_config = normalize_input_storage(sandbox_yaml.get("input_storage"))

    pool_size, warm_pool_size, startup_submit_count, followup_submit_batch = derive_pool_sizing(
        configured_pool_size=int(args.pool_size),
        pool_size_override=0,
        multiplier=float(args.multiplier),
    )

    job_id = requested_job_id or uuid.uuid4().hex
    max_workers = int(args.max_workers) if int(args.max_workers or 0) > 0 else None

    _validate_gateway_route_key(str(args.llm_model), arg_name="--llm-model")
    agent_config = getattr(args, "agent_config", None)
    agent_start_config = getattr(args, "agent_start_config", None)

    storage_type = str(args.storage_type or "sqlite").strip().lower()
    sub_job_size = getattr(args, "sub_job_size", None)
    if sub_job_size is not None and (sub_job_size < 1 or storage_type != "cloud"):
        raise ValueError("--sub-job-size requires a positive integer and --storage-type cloud")
    resume_workers_stopped = bool(getattr(args, "resume_workers_stopped", False))
    if resume_workers_stopped and not resume:
        raise ValueError("--resume-workers-stopped requires --resume")
    stop_after_success_score = getattr(args, "stop_after_success_score", None)
    if stop_after_success_score is not None:
        if storage_type != "cloud":
            raise ValueError("--stop-after-success-score requires --storage-type cloud")
        if not 0 <= stop_after_success_score <= 10:
            raise ValueError("--stop-after-success-score must be a finite number between 0 and 10")
    db_url = _db_url_for_storage(storage_type, getattr(args, "db_path", None))
    _validate_storage_db_url(storage_type, db_url)

    return SimulationRunConfig(
        job_id=job_id,
        agent_root=str(args.agent_root),
        agent_config=None if agent_config is None else str(agent_config),
        agent_start_config=None if agent_start_config is None else str(agent_start_config),
        storage_type=storage_type,
        db_url=db_url,
        pool_size=pool_size,
        warm_pool_size=warm_pool_size,
        startup_submit_count=startup_submit_count,
        followup_submit_batch=followup_submit_batch,
        mode=mode,
        gateway_base_url=str(args.gateway_base_url).rstrip("/"),
        llm_model=str(args.llm_model),
        llm_temperature=float(args.llm_temperature),
        max_steps=int(args.max_steps),
        agent_start_timeout_s=float(args.agent_start_timeout_s),
        docker_bin=str(args.docker_bin or "docker"),
        docker_pull_policy=str(args.docker_pull_policy or "never").strip().lower(),
        docker_image_archive_dir=str(getattr(args, "docker_image_archive_dir", "") or "").strip(),
        cleanup_docker_image=bool(getattr(args, "cleanup_docker_image", False)),
        docker_startup_concurrency=max(1, int(args.docker_startup_concurrency or 1)),
        agent_start_timeout_grace_s=_float_at_least(
            getattr(args, "agent_start_timeout_grace_s", 120.0),
            default=120.0,
            minimum=0.0,
        ),
        container_refill_timeout_s=_float_at_least(
            getattr(args, "container_refill_timeout_s", 300.0),
            default=300.0,
            minimum=1.0,
        ),
        row_wait_timeout_s=_float_at_least(
            getattr(args, "row_wait_timeout_s", 60.0),
            default=60.0,
            minimum=1.0,
        ),
        row_fetch_timeout_s=_float_at_least(
            getattr(args, "row_fetch_timeout_s", 30.0),
            default=30.0,
            minimum=1.0,
        ),
        gateway_close_timeout_s=_float_at_least(
            getattr(args, "gateway_close_timeout_s", 120.0),
            default=120.0,
            minimum=1.0,
        ),
        gateway_close_retries=_int_at_least(
            getattr(args, "gateway_close_retries", 1),
            default=1,
            minimum=0,
        ),
        gateway_close_retry_backoff_s=_float_at_least(
            getattr(args, "gateway_close_retry_backoff_s", 10.0),
            default=10.0,
            minimum=0.0,
        ),
        shutdown_timeout_s=_float_at_least(
            getattr(args, "shutdown_timeout_s", 120.0),
            default=120.0,
            minimum=1.0,
        ),
        docker_command_timeout_s=_float_at_least(
            getattr(args, "docker_command_timeout_s", 300.0),
            default=300.0,
            minimum=1.0,
        ),
        docker_start_timeout_s=_float_at_least(
            getattr(args, "docker_start_timeout_s", 300.0),
            default=300.0,
            minimum=1.0,
        ),
        docker_remove_timeout_s=_float_at_least(
            getattr(args, "docker_remove_timeout_s", 120.0),
            default=120.0,
            minimum=1.0,
        ),
        docker_stop_timeout_s=_float_at_least(
            getattr(args, "docker_stop_timeout_s", 10.0),
            default=10.0,
            minimum=1.0,
        ),
        docker_inspect_timeout_s=_float_at_least(
            getattr(args, "docker_inspect_timeout_s", 10.0),
            default=10.0,
            minimum=1.0,
        ),
        docker_remove_retries=_int_at_least(
            getattr(args, "docker_remove_retries", 3),
            default=3,
            minimum=1,
        ),
        docker_remove_retry_delay_s=_float_at_least(
            getattr(args, "docker_remove_retry_delay_s", 2.0),
            default=2.0,
            minimum=0.0,
        ),
        docker_lifecycle_timeout_s=_float_at_least(
            getattr(args, "docker_lifecycle_timeout_s", 60.0),
            default=60.0,
            minimum=1.0,
        ),
        rjob_config=rjob_section,
        sandbox_config=sandbox_section,
        input_storage_config=input_storage_config,
        cleanup_docker_container=bool(getattr(args, "cleanup_docker_container", True)),
        cleanup_stale_docker_containers=bool(getattr(args, "cleanup_stale_docker_containers", True)),
        max_workers=max_workers,
        rebuild_table=bool(args.rebuild_table),
        resume=resume,
        resume_clean_files_root=resume_clean_files_root,
        confirm_cloud_delete_job_id=str(
            getattr(args, "confirm_cloud_delete_job_id", "") or ""
        ).strip(),
        confirm_production=bool(getattr(args, "confirm_production", False)),
        enable_buffer=bool(args.enable_buffer),
        buffer_size=int(args.buffer_size),
        flush_interval=float(args.flush_interval),
        rl_group_size=int(args.rl_group_size),
        rl_epoch=max(1, int(args.rl_epoch)),
        repeat_dataset_sequence=bool(getattr(args, "repeat_dataset_sequence", False)),
        stop_after_success_score=stop_after_success_score,
        sub_job_size=sub_job_size,
        resume_workers_stopped=resume_workers_stopped,
        evaluation_enabled=bool(args.evaluation_enabled),
        circuit_breaker_enabled=bool(getattr(args, "circuit_breaker", True)),
        circuit_breaker_window=_int_at_least(getattr(args, "circuit_breaker_window", 50), default=50, minimum=1),
        circuit_breaker_min_samples=_int_at_least(
            getattr(args, "circuit_breaker_min_samples", 20),
            default=20,
            minimum=1,
        ),
        circuit_breaker_failure_rate=_rate_or_default(
            getattr(args, "circuit_breaker_failure_rate", 0.8),
            default=0.8,
        ),
        circuit_breaker_timeout_rate=_rate_or_default(
            getattr(args, "circuit_breaker_timeout_rate", 0.5),
            default=0.5,
        ),
        circuit_breaker_consecutive_timeouts=_int_at_least(
            getattr(args, "circuit_breaker_consecutive_timeouts", 5),
            default=5,
            minimum=1,
        ),
    )


def _db_url_for_storage(storage_type: str, raw_db_path: Any) -> str:
    if storage_type == "sqlite":
        return str(raw_db_path or DEFAULT_SQLITE_DB_URL).strip()
    if storage_type == "cloud":
        if raw_db_path:
            log.warning("cloud storage ignores --db-path and uses wt-data-gateway default database URIs")
        return ""
    raise ValueError(f"Unsupported storage type: {storage_type!r}")


def _validate_storage_db_url(storage_type: str, db_url: str) -> None:
    if db_url.startswith("--db-path"):
        raise ValueError("--db-path value must be a URI only, for example sqlite://env_trajs.db")
    if storage_type == "sqlite" and not db_url.startswith("sqlite://"):
        raise ValueError(f"sqlite storage requires a sqlite:// db path, got {db_url!r}")


def _float_at_least(value: Any, *, default: float, minimum: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    return max(float(minimum), number)


def _int_at_least(value: Any, *, default: int, minimum: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return int(default)
    return max(int(minimum), number)


def _rate_or_default(value: Any, *, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    return min(1.0, max(0.0, number))


def derive_pool_sizing(
    configured_pool_size: int,
    pool_size_override: int,
    multiplier: float,
) -> Tuple[int, int, int, int]:
    base_pool_size = int(configured_pool_size or 1)
    if int(pool_size_override) > 0:
        base_pool_size = int(pool_size_override)

    normalized_multiplier = float(multiplier) if float(multiplier) > 0.0 else 1.2
    warm_pool_size = math.ceil(base_pool_size * normalized_multiplier)
    startup_submit_count = max(base_pool_size * 2, warm_pool_size)
    followup_submit_batch = max(1, base_pool_size)
    return base_pool_size, warm_pool_size, startup_submit_count, followup_submit_batch


def build_manager_runtime_config(cfg: SimulationRunConfig) -> Dict[str, Any]:
    rjob_cfg = dict(cfg.rjob_config or {})
    env_types = load_agent_start_config(cfg.agent_start_config)
    # These runners append their session ID to their own configured Gateway base.
    for runtimes in env_types.values():
        for runtime in runtimes.values():
            env = runtime.get("env", {})
            for key in ("PATCHEVAL_CLAUDE_GATEWAY_BASE_URL", "PATCHEVAL_OPENHANDS_GATEWAY_BASE_URL"):
                if env.get(key):
                    env[key] = job_sessions_url(env[key], cfg.job_id)
    database_cfg: Dict[str, Any] = {"driver": cfg.storage_type}
    if cfg.storage_type == "sqlite":
        database_cfg["sqlite_path"] = cfg.db_url

    return {
        "mode": cfg.mode,
        "pool_size": int(cfg.warm_pool_size),
        "row_wait_timeout_s": float(cfg.row_wait_timeout_s),
        "row_fetch_timeout_s": float(cfg.row_fetch_timeout_s),
        "database": database_cfg,
        "cluster": {
            "gateway_base_url": cfg.gateway_base_url,
            "docker": {
                "bin": cfg.docker_bin,
                "pull_policy": cfg.docker_pull_policy,
                "image_archive_dir": cfg.docker_image_archive_dir,
                "cleanup_image_on_finish": bool(cfg.cleanup_docker_image),
                "startup_concurrency": int(cfg.docker_startup_concurrency),
                "cleanup_container_on_finish": bool(cfg.cleanup_docker_container),
                "remove_on_close": bool(cfg.cleanup_docker_container),
                "cleanup_stale_on_start": bool(
                    cfg.cleanup_docker_container and cfg.cleanup_stale_docker_containers
                ),
                "command_timeout_s": float(cfg.docker_command_timeout_s),
                "start_timeout_s": float(cfg.docker_start_timeout_s),
                "remove_timeout_s": float(cfg.docker_remove_timeout_s),
                "stop_timeout_s": float(cfg.docker_stop_timeout_s),
                "inspect_timeout_s": float(cfg.docker_inspect_timeout_s),
                "remove_retries": int(cfg.docker_remove_retries),
                "remove_retry_delay_s": float(cfg.docker_remove_retry_delay_s),
                "lifecycle_timeout_s": float(cfg.docker_lifecycle_timeout_s),
                "labels": {
                    "safactory.job_id": cfg.job_id,
                    "safactory.runtime": cfg.mode,
                },
            },
            "rjob": rjob_cfg,
            "sandbox": dict(cfg.sandbox_config or {}),
            "env_types": env_types,
        },
    }


def load_agent_start_config(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}

    cfg_path = Path(path).expanduser()
    if not cfg_path.is_absolute():
        cfg_path = Path.cwd() / cfg_path

    cfg = load_yaml_file(str(cfg_path))
    if "agents" in cfg:
        agents = cfg.get("agents")
        if not isinstance(agents, dict):
            raise ValueError(f"agents must be a mapping in {cfg_path}")
        return {str(agent_name): _normalize_agent_start_entry(agent_name, spec, cfg_path) for agent_name, spec in agents.items()}

    agent_name = str(cfg.get("agent_name") or "").strip()
    if not agent_name:
        raise ValueError(f"agent start config requires agent_name or agents mapping: {cfg_path}")
    return {
        agent_name: _normalize_agent_start_entry(agent_name, cfg, cfg_path)
    }


def _normalize_agent_start_entry(agent_name: Any, spec: Any, cfg_path: Path) -> Dict[str, Any]:
    docker = _normalize_agent_start_docker(agent_name, spec, cfg_path)
    return {
        "docker": docker,
        "rjob": _normalize_agent_start_rjob(agent_name, spec, cfg_path),
        "sandbox": _normalize_agent_start_sandbox(agent_name, spec, cfg_path, docker),
    }


def _normalize_agent_start_docker(agent_name: Any, spec: Any, cfg_path: Path) -> Dict[str, Any]:
    if not isinstance(spec, dict):
        raise ValueError(f"agent start config for {agent_name!r} must be a mapping in {cfg_path}")

    container = spec.get("container")
    if container is None:
        container = spec
    if not isinstance(container, dict):
        raise ValueError(f"container config for {agent_name!r} must be a mapping in {cfg_path}")

    docker: Dict[str, Any] = {}
    _copy_non_empty(container, docker, "workdir")
    _copy_non_empty(container, docker, "idle_command")
    _copy_non_empty(container, docker, "run_command")
    _copy_non_empty(container, docker, "result_mode")
    _copy_non_empty(container, docker, "run_result_mode")
    _copy_non_empty(container, docker, "network")
    _copy_non_empty(container, docker, "platform")

    if "env" in container:
        env = container.get("env") or {}
        if not isinstance(env, dict):
            raise ValueError(f"container.env for {agent_name!r} must be a mapping in {cfg_path}")
        docker["env"] = {str(key): str(value) for key, value in env.items()}

    runner_entrypoint = _normalize_runner_entrypoint(container.get("runner_entrypoint"), cfg_path)
    if runner_entrypoint:
        docker["runner_entrypoint"] = runner_entrypoint
        entrypoint_command = str(runner_entrypoint.get("command") or "").strip()
        if entrypoint_command:
            existing_run_command = str(docker.get("run_command") or "").strip()
            if existing_run_command and existing_run_command != entrypoint_command:
                raise ValueError(
                    f"container.runner_entrypoint.command conflicts with run_command for {agent_name!r} "
                    f"in {cfg_path}"
                )
            docker["run_command"] = entrypoint_command

    install_runner_script = bool(container.get("install_runner_script", False))
    mounts = container.get("mounts", container.get("volumes", [])) or []
    if isinstance(mounts, (str, dict)):
        mounts = [mounts]
    if not isinstance(mounts, list):
        raise ValueError(f"container.mounts for {agent_name!r} must be a list in {cfg_path}")
    normalized_mounts = [_normalize_mount(mount, cfg_path) for mount in mounts]
    _resolve_relative_mount_references(docker, mounts, normalized_mounts)
    runner_mount = _mount_from_runner_entrypoint(runner_entrypoint)
    if runner_mount and not install_runner_script:
        _append_mount_if_missing(normalized_mounts, runner_mount, agent_name=agent_name, cfg_path=cfg_path)
    docker["volumes"] = normalized_mounts

    extra_args = container.get("extra_args", []) or []
    if isinstance(extra_args, str):
        docker["extra_args"] = extra_args
    elif isinstance(extra_args, list):
        docker["extra_args"] = [str(item) for item in extra_args]
    else:
        raise ValueError(f"container.extra_args for {agent_name!r} must be a string or list in {cfg_path}")

    docker["install_runner_script"] = install_runner_script
    if install_runner_script and runner_entrypoint:
        runner_source = str(runner_entrypoint.get("source") or "").strip()
        runner_target = str(runner_entrypoint.get("target") or "").strip()
        if not runner_source or not Path(runner_source).is_file():
            raise ValueError(
                f"container.install_runner_script requires runner_entrypoint.source to be a file "
                f"for {agent_name!r} in {cfg_path}, got {runner_source!r}"
            )
        if not runner_target:
            raise ValueError(
                f"container.install_runner_script requires runner_entrypoint.target "
                f"for {agent_name!r} in {cfg_path}"
            )
        docker["runner_script_host_path"] = runner_source
        docker["runner_container_path"] = runner_target
    return docker


def _normalize_agent_start_rjob(agent_name: Any, spec: Any, cfg_path: Path) -> Dict[str, Any]:
    if not isinstance(spec, dict):
        raise ValueError(f"agent start config for {agent_name!r} must be a mapping in {cfg_path}")

    rjob_raw = spec.get("rjob", {}) or {}
    if not isinstance(rjob_raw, dict):
        raise ValueError(f"rjob config for {agent_name!r} must be a mapping in {cfg_path}")

    rjob: Dict[str, Any] = {}
    for key in (
        "charged_group",
        "private_machine",
        "image_pull_policy",
        "auto_delete_duration",
        "packaging_dir",
        "yaml_file_dump_path",
        "gateway_base_url",
        "name_prefix",
        "task_name",
        "container_name",
        "user",
        "preemptible",
        "topo_group",
        "max_wait_duration",
        "max_running_duration",
        "embed_python_bin",
        "python_bin",
    ):
        _copy_non_empty(rjob_raw, rjob, key)

    for key in (
        "cleanup_on_finish",
        "cleanup_on_failure",
        "keep_failed_jobs",
        "no_packaging",
        "dry_run",
        "predict_only",
        "top",
        "host_network",
        "enable_sshd",
        "gang_start",
        "share_host_shm",
        "privileged",
        "daemon",
    ):
        if key in rjob_raw:
            rjob[key] = bool(rjob_raw.get(key))

    for key in (
        "replicas",
        "poll_interval_s",
        "starting_timeout_s",
        "running_timeout_s",
        "resume_cleanup_timeout_s",
        "resume_cleanup_poll_interval_s",
        "termination_grace_period_seconds",
        "local_storage_in_mb",
    ):
        if key in rjob_raw and rjob_raw.get(key) is not None:
            value = rjob_raw.get(key)
            rjob[key] = (
                float(value)
                if key
                in {
                    "poll_interval_s",
                    "starting_timeout_s",
                    "running_timeout_s",
                    "resume_cleanup_timeout_s",
                    "resume_cleanup_poll_interval_s",
                }
                else int(value)
            )

    for key in ("env", "labels", "annotations", "resources", "requests", "affinity"):
        if key in rjob_raw:
            value = rjob_raw.get(key) or {}
            if not isinstance(value, dict):
                raise ValueError(f"rjob.{key} for {agent_name!r} must be a mapping in {cfg_path}")
            rjob[key] = {str(k): v for k, v in value.items()}

    for key in ("mount_config", "mount", "before_script", "depends_on"):
        if key in rjob_raw:
            value = rjob_raw.get(key) or []
            if isinstance(value, str):
                rjob[key] = [value]
            elif isinstance(value, list):
                rjob[key] = [str(item) for item in value]
            else:
                raise ValueError(f"rjob.{key} for {agent_name!r} must be a string or list in {cfg_path}")

    if "embedded_files" in rjob_raw:
        value = rjob_raw.get("embedded_files") or []
        if not isinstance(value, list):
            raise ValueError(f"rjob.embedded_files for {agent_name!r} must be a list in {cfg_path}")
        rjob["embedded_files"] = [_normalize_embedded_file(item, cfg_path) for item in value]

    return rjob


def _normalize_agent_start_sandbox(
    agent_name: Any,
    spec: Any,
    cfg_path: Path,
    docker: Dict[str, Any],
) -> Dict[str, Any]:
    if not isinstance(spec, dict):
        raise ValueError(f"agent start config for {agent_name!r} must be a mapping in {cfg_path}")
    raw = spec.get("sandbox", {}) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"sandbox config for {agent_name!r} must be a mapping in {cfg_path}")
    raw = _canonicalize_sandbox_input(raw, context=f" for {agent_name!r} in {cfg_path}")
    if "required_mount_paths" in raw:
        raise ValueError(
            f"sandbox.required_mount_paths for {agent_name!r} is not supported in {cfg_path}: "
            "declare mounts explicitly via sandbox.volumes"
        )

    sandbox: Dict[str, Any] = {}
    for key in (
        "domain",
        "protocol",
        "project",
        "project_env",
        "api_key",
        "api_key_env",
        "workdir",
        "run_command",
        "result_mode",
        "gateway_base_url",
        "result_artifact_root",
    ):
        _copy_non_empty(raw, sandbox, key)
    sandbox.setdefault("workdir", str(docker.get("workdir") or ""))
    sandbox.setdefault("run_command", str(docker.get("run_command") or ""))
    sandbox.setdefault("result_mode", str(docker.get("result_mode") or docker.get("run_result_mode") or "json"))

    env = {str(key): str(value) for key, value in dict(docker.get("env") or {}).items()}
    raw_env = raw.get("env", {}) or {}
    if not isinstance(raw_env, dict):
        raise ValueError(f"sandbox.env for {agent_name!r} must be a mapping in {cfg_path}")
    env.update({str(key): str(value) for key, value in raw_env.items()})
    sandbox["env"] = env

    resources = raw.get("resource", raw.get("resources", {})) or {}
    if not isinstance(resources, dict):
        raise ValueError(f"sandbox.resources for {agent_name!r} must be a mapping in {cfg_path}")
    sandbox["resource"] = {str(key): str(value) for key, value in resources.items()}
    extensions = raw.get("extensions", {}) or {}
    if not isinstance(extensions, dict):
        raise ValueError(f"sandbox.extensions for {agent_name!r} must be a mapping in {cfg_path}")
    sandbox["extensions"] = {str(key): str(value) for key, value in extensions.items()}

    # Keep supplied values raw; the backend normalizes after the global merge.
    for key in (
        "idle_entrypoint", "lifecycle_minutes", "command_port",
        *_SANDBOX_TIMEOUT_KEYS,
    ):
        if raw.get(key) is not None:
            sandbox[key] = raw[key]
    for key in _SANDBOX_BOOL_KEYS:
        if key in raw:
            sandbox[key] = raw[key]

    if "volumes" in raw:
        raw_volumes = raw.get("volumes") or []
        if not isinstance(raw_volumes, list):
            raise ValueError(f"sandbox.volumes for {agent_name!r} must be a list in {cfg_path}")
        sandbox["volumes"] = list(raw_volumes)
    # Shared by Docker/RJob parsing; Sandbox's effective-config validation rejects
    # local network overrides. Preserve even null so it cannot be silently ignored.
    for key in ("network", "network_policy", "networkPolicy"):
        if key in raw:
            sandbox[key] = raw[key]
    if "metadata" in raw:
        value = raw.get("metadata") or {}
        if not isinstance(value, dict):
            raise ValueError(f"sandbox.metadata for {agent_name!r} must be a mapping in {cfg_path}")
        sandbox["metadata"] = dict(value)
    raw_embedded = raw.get("embedded_files", []) or []
    if not isinstance(raw_embedded, list):
        raise ValueError(f"sandbox.embedded_files for {agent_name!r} must be a list in {cfg_path}")
    embedded = [_normalize_embedded_file(item, cfg_path) for item in raw_embedded]
    runner = docker.get("runner_entrypoint") or {}
    if runner:
        sandbox["runner_entrypoint"] = dict(runner)
    if runner.get("source") and runner.get("target"):
        runner_file = {"source": str(runner["source"]), "target": str(runner["target"])}
        if runner_file not in embedded:
            embedded.append(runner_file)
    sandbox["embedded_files"] = embedded
    return sandbox


def _copy_non_empty(src: Dict[str, Any], dst: Dict[str, Any], key: str) -> None:
    value = src.get(key)
    if value is not None and str(value).strip():
        dst[key] = str(value)


def _normalize_runner_entrypoint(value: Any, cfg_path: Path) -> Dict[str, str]:
    if value is None:
        return {}
    if isinstance(value, str):
        command = value.strip()
        if not command:
            return {}
        return {"command": command}
    if not isinstance(value, dict):
        raise ValueError(f"container.runner_entrypoint must be a mapping or string in {cfg_path}")

    source = value.get("source") or value.get("hostPath") or value.get("host_path")
    target = value.get("target") or value.get("containerPath") or value.get("container_path")
    command = value.get("command") or value.get("run_command")
    mode = str(value.get("mode") or "ro").strip() or "ro"

    normalized: Dict[str, str] = {}
    if source:
        source_path = Path(str(source)).expanduser()
        if not source_path.is_absolute():
            source_path = (cfg_path.parent / source_path).resolve(strict=False)
        normalized["source"] = str(source_path)
    if target:
        normalized["target"] = str(target)
    if command:
        normalized["command"] = str(command)
    if mode:
        normalized["mode"] = mode

    if normalized.get("source") and not normalized.get("target"):
        raise ValueError(f"container.runner_entrypoint.source requires target in {cfg_path}")
    if normalized.get("target") and not normalized.get("command"):
        raise ValueError(f"container.runner_entrypoint.target requires command in {cfg_path}")
    if not normalized.get("source") and not normalized.get("command"):
        raise ValueError(f"container.runner_entrypoint requires source or command in {cfg_path}")
    return normalized


def _mount_from_runner_entrypoint(entrypoint: Dict[str, str]) -> Dict[str, str]:
    source = str(entrypoint.get("source") or "").strip()
    target = str(entrypoint.get("target") or "").strip()
    if not source or not target:
        return {}
    return {
        "source": source,
        "target": target,
        "mode": str(entrypoint.get("mode") or "ro").strip() or "ro",
    }


def _append_mount_if_missing(
    mounts: List[Any],
    mount: Dict[str, str],
    *,
    agent_name: Any,
    cfg_path: Path,
) -> None:
    source = str(mount.get("source") or "").strip()
    target = str(mount.get("target") or "").strip()
    for existing in mounts:
        if not isinstance(existing, dict):
            continue
        existing_source = str(
            existing.get("source") or existing.get("hostPath") or existing.get("host_path") or ""
        ).strip()
        existing_target = str(
            existing.get("target") or existing.get("containerPath") or existing.get("container_path") or ""
        ).strip()
        if existing_source == source and existing_target == target:
            return
        if existing_target == target:
            raise ValueError(
                f"container.runner_entrypoint target conflicts with an existing mount for {agent_name!r} "
                f"in {cfg_path}: {target}"
            )
    mounts.append(mount)


def _normalize_mount(mount: Any, cfg_path: Path) -> Any:
    if isinstance(mount, str):
        return mount
    if not isinstance(mount, dict):
        raise ValueError(f"mount entries must be strings or mappings in {cfg_path}")

    normalized = dict(mount)
    source = normalized.get("source") or normalized.get("hostPath") or normalized.get("host_path")
    if source:
        source_path = Path(str(source)).expanduser()
        if not source_path.is_absolute():
            source_path = (Path.cwd() / source_path).resolve(strict=False)
        normalized["source"] = str(source_path)
    return normalized


def _resolve_relative_mount_references(
    docker: Dict[str, Any],
    mounts: List[Any],
    normalized_mounts: List[Any],
) -> None:
    """Resolve repeated relative mount paths to the normalized host path.

    Some Docker-outside-of-Docker workloads must mount a host directory at the
    exact same absolute path inside their controller container. Start configs
    can express that portably by repeating one relative path as the mount
    source, mount target, workdir, and environment value. The source is
    normalized first; every exact reference to it then receives that value.
    """
    aliases: Dict[str, str] = {}
    for raw_mount, normalized_mount in zip(mounts, normalized_mounts):
        if not isinstance(raw_mount, dict) or not isinstance(normalized_mount, dict):
            continue
        raw_source = (
            raw_mount.get("source")
            or raw_mount.get("hostPath")
            or raw_mount.get("host_path")
        )
        normalized_source = normalized_mount.get("source")
        if not raw_source or not normalized_source:
            continue
        source_text = str(raw_source)
        if Path(source_text).expanduser().is_absolute():
            continue
        aliases[source_text] = str(normalized_source)

    if not aliases:
        return

    for normalized_mount in normalized_mounts:
        if not isinstance(normalized_mount, dict):
            continue
        target = normalized_mount.get("target")
        if target is None:
            target = normalized_mount.get("containerPath") or normalized_mount.get("container_path")
        resolved_target = aliases.get(str(target))
        if resolved_target:
            normalized_mount["target"] = resolved_target

    workdir = str(docker.get("workdir") or "")
    if workdir in aliases:
        docker["workdir"] = aliases[workdir]

    env = docker.get("env")
    if isinstance(env, dict):
        docker["env"] = {
            key: aliases.get(str(value), str(value))
            for key, value in env.items()
        }


def _normalize_embedded_file(item: Any, cfg_path: Path) -> Dict[str, str]:
    if not isinstance(item, dict):
        raise ValueError(f"embedded_files entries must be mappings in {cfg_path}")
    source = item.get("source") or item.get("hostPath") or item.get("host_path")
    target = item.get("target") or item.get("containerPath") or item.get("container_path")
    if not source or not target:
        raise ValueError(f"embedded_files entries require source and target in {cfg_path}")
    source_path = Path(str(source)).expanduser()
    if not source_path.is_absolute():
        source_path = (cfg_path.parent / source_path).resolve(strict=False)
    return {"source": str(source_path), "target": str(target)}


def expand_rl_group_size(yaml_config_list: List[Dict[str, Any]], group_size: int) -> List[Dict[str, Any]]:
    if int(group_size) <= 0:
        return yaml_config_list
    expanded = [dict(item) for item in yaml_config_list]
    for item in expanded:
        item["env_num"] = int(group_size)
    log.debug("Override agent parallelism env_num=%d for %d config(s)", int(group_size), len(expanded))
    return expanded


def expand_rl_epoch(yaml_config_list: List[Dict[str, Any]], epoch: int) -> List[Dict[str, Any]]:
    epoch = max(1, int(epoch))
    if epoch <= 1:
        return yaml_config_list

    expanded = list(yaml_config_list)
    base_configs = list(yaml_config_list)
    num_tasks = len(base_configs)
    for epoch_idx in range(1, epoch):
        for item in base_configs:
            epoch_item = dict(item)
            epoch_item["task_idx"] = item.get("task_idx", 1) + epoch_idx * num_tasks
            expanded.append(epoch_item)
    log.debug("rl_epoch=%d: expanded %d configs to %d configs", epoch, num_tasks, len(expanded))
    return expanded


def load_yaml_file(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid yaml root (expected dict): {path}")
    return cfg


def set_nested(cfg: Dict[str, Any], path: List[str], value: Any) -> None:
    cur: Dict[str, Any] = cfg
    for key in path[:-1]:
        nxt = cur.get(key)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[key] = nxt
        cur = nxt
    cur[path[-1]] = value


def _validate_gateway_route_key(model: str, *, arg_name: str = "--llm-model") -> None:
    normalized_model = str(model or "").strip()
    placeholder_models = {
        "YOUR_ROUTE",
        "YOUR_MODEL",
        "YOUR_GATEWAY_ROUTE_KEY",
        "YOUR_LLM_MODEL",
        "YOUR_EVALUATION_MODEL",
    }
    if normalized_model.upper() in placeholder_models:
        raise ValueError(
            f"{arg_name} must be a real gateway llm_routes key, got placeholder {model!r}"
        )

    gateway_config_path = os.environ.get("AIEVOBOX_GATEWAY_CONFIG")
    if not gateway_config_path:
        log.debug("AIEVOBOX_GATEWAY_CONFIG is unset; skip gateway route-key validation")
        return

    try:
        from gateway.config import load_gateway_config
    except Exception:
        log.debug("gateway config module is unavailable; skip route-key validation", exc_info=True)
        return

    try:
        gateway_cfg = load_gateway_config(gateway_config_path)
    except Exception:
        log.debug("gateway config could not be loaded; skip route-key validation", exc_info=True)
        return

    routes = gateway_cfg.llm_routes or {}
    if routes and model not in routes:
        log.debug(
            "%s=%r is absent from the static gateway config; defer to the live model registry",
            arg_name,
            model,
        )
