from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from copy import deepcopy
from typing import Any, Dict

SAFACTORY_INTERNAL_ENV_KEY = "__safactory_internal__"


def pending_env_digest(env_ids: Iterable[str]) -> str:
    encoded = json.dumps(sorted(env_ids), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def session_sub_job_id(env_params: Dict[str, Any] | None) -> str | None:
    """Read the assignment made by the launcher, before stripping runtime metadata."""
    internal = (env_params or {}).get(SAFACTORY_INTERNAL_ENV_KEY, {})
    if not isinstance(internal, dict):
        raise ValueError("malformed internal environment metadata")
    if "sub_job_id" not in internal:
        return None
    shard = internal["sub_job_id"]
    if not isinstance(shard, str) or not shard.strip() or shard != shard.strip():
        raise ValueError("invalid session sub_job_id")
    return shard


def strip_internal_env_params(env_params: Dict[str, Any] | None) -> Dict[str, Any]:
    """Return env params safe to expose to the target agent."""
    if not isinstance(env_params, dict):
        return {}
    public_params = deepcopy(env_params)
    public_params.pop(SAFACTORY_INTERNAL_ENV_KEY, None)
    return public_params
