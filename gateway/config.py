from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, fields, replace
from typing import Any

import yaml


@dataclass(frozen=True)
class LLMRouteConfig:
    base_url: str
    api_key: str | list[str] | None = field(default=None, repr=False)
    anthropic_interleaved_thinking: bool = True


@dataclass(frozen=True)
class GatewayConfig:
    listen_port: int = 8080
    upstream_max_connections: int = 2048
    upstream_request_timeout_s: float = 600.0
    upstream_connect_timeout_s: float = 10.0
    telemetry_mode: str = "strict"
    telemetry_max_queue_size: int = 10240
    telemetry_batch_size: int = 200
    telemetry_flush_interval_ms: int = 100
    telemetry_writer_count: int = 4
    telemetry_async_cloud_writes: bool = True
    session_cache_ttl_s: int = 1800
    drain_timeout_s: int = 30
    storage_type: str = "cloud"
    storage_config: dict[str, Any] | None = None
    llm_routes: dict[str, LLMRouteConfig] | None = None
    route_probe_timeout_s: float = 15.0
    route_registration_timeout_s: float = 120.0

    def __post_init__(self) -> None:
        storage_type = str(self.storage_type or "").strip().lower()
        if storage_type != "cloud":
            raise ValueError("storage_type must be cloud")
        object.__setattr__(self, "storage_type", storage_type)
        object.__setattr__(self, "storage_config", _storage_config(self.storage_config))

        if type(self.upstream_max_connections) is not int or self.upstream_max_connections < 0:
            raise ValueError("upstream_max_connections must be a non-negative integer")
        if self.telemetry_mode == "durable_async":
            raise ValueError(
                "telemetry_mode='durable_async' requires a durable outbox and is not implemented yet"
            )
        if self.telemetry_mode not in {"best_effort", "strict"}:
            raise ValueError("telemetry_mode must be one of: best_effort, strict")
        if int(self.telemetry_writer_count) <= 0:
            raise ValueError("telemetry_writer_count must be positive")
        if int(self.telemetry_max_queue_size) <= 0:
            raise ValueError("telemetry.max_queue_size must be positive")
        if any(not math.isfinite(value) or value <= 0 for value in (
            self.route_probe_timeout_s, self.route_registration_timeout_s,
        )):
            raise ValueError("route probe and registration timeouts must be positive")


def load_gateway_config(path: str | None = None) -> GatewayConfig:
    file_data = _load_file(path) if path else {}
    cfg = _dict_to_config(file_data)

    return cfg if cfg.llm_routes else replace(cfg, llm_routes=_default_routes())


def _load_file(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        if path.endswith(".json"):
            return json.load(fh)
        return yaml.safe_load(fh) or {}


def _dict_to_config(data: dict[str, Any]) -> GatewayConfig:
    normalized = dict(data)
    telemetry = normalized.pop("telemetry", None)
    if isinstance(telemetry, dict):
        for key, value in telemetry.items():
            normalized.setdefault(f"telemetry_{key}", value)
        if "queue_max_size" in telemetry:
            normalized.setdefault("telemetry_max_queue_size", telemetry["queue_max_size"])
    # Preserve existing deployments' queue budgets until their YAML is migrated.
    normalized.setdefault("telemetry_max_queue_size", normalized.get("max_queue_size"))

    known = {field.name for field in fields(GatewayConfig)}
    kwargs = {key: value for key, value in normalized.items() if key in known and value is not None}

    if "llm_routes" in kwargs:
        kwargs["llm_routes"] = _routes_from_mapping(kwargs["llm_routes"])

    return GatewayConfig(**kwargs)


def _storage_config(raw: Any) -> dict[str, Any]:
    if raw is None:
        storage_config: dict[str, Any] = {}
    elif isinstance(raw, dict):
        storage_config = dict(raw)
    else:
        raise ValueError("storage_config must be a mapping")

    # Database URIs come from the same WT SDK environment as the launcher.
    storage_config.pop("db_url", None)
    storage_config.pop("env_config_db_url", None)
    return storage_config


def _routes_from_mapping(raw: Any) -> dict[str, LLMRouteConfig]:
    if not isinstance(raw, dict):
        raise ValueError("llm_routes must be a mapping from model name to route config")

    routes: dict[str, LLMRouteConfig] = {}
    for model, value in raw.items():
        if not isinstance(value, dict):
            raise ValueError(f"llm_routes[{model!r}] must be a mapping")
        routes[str(model)] = _route_from_mapping(value)
    return routes


def _route_from_mapping(data: dict[str, Any]) -> LLMRouteConfig:
    if "base_url" not in data:
        raise ValueError("LLM route config requires base_url")
    anthropic_interleaved_thinking = data.get(
        "anthropic_interleaved_thinking", True
    )
    if not isinstance(anthropic_interleaved_thinking, bool):
        raise ValueError("anthropic_interleaved_thinking must be a boolean")
    return LLMRouteConfig(
        base_url=str(data["base_url"]).rstrip("/"),
        api_key=data.get("api_key"),
        anthropic_interleaved_thinking=anthropic_interleaved_thinking,
    )


def _default_routes() -> dict[str, LLMRouteConfig]:
    route = LLMRouteConfig(
        base_url="http://127.0.0.1:8001/v1",
    )
    return {"default": route}
