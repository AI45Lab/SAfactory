"""Gateway-owned construction and lifecycle selection for persisted trajectory rows."""

from __future__ import annotations

from typing import Any, Dict, Optional

from core.data_manager.contracts import gateway_record_id
from gateway.models import GatewaySessionBinding, GatewayTelemetryRecord


def build_gateway_step_row(
    *,
    binding: GatewaySessionBinding,
    record: GatewayTelemetryRecord,
    messages: Any,
    response: Any,
    metadata: Dict[str, Any],
    dataset: Any = None,
    provider_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    meta_json = dict(metadata)
    job_id = record.job_id or binding.job_id
    if not job_id or (binding.job_id and binding.job_id != job_id):
        raise ValueError("Gateway trajectory requires a consistent URL job_id")
    if binding.sub_job_id and record.session_id != binding.session_id:
        raise ValueError("split trajectory session does not match its binding")
    meta_json["dataset"] = dataset
    if provider_meta:
        meta_json.update(provider_meta)
    record_id = gateway_record_id(job_id, record.session_id, record.seq_id, record.requested_model, record.event_type)
    return {
        "record_id": record_id,
        "session_id": record.session_id,
        "env_id": record.session_id,
        "step_id": record.seq_id,
        "env_name": binding.env_name or "gateway",
        "llm_model": record.requested_model,
        "group_id": binding.group_id or "",
        "job_id": job_id,
        **({"sub_job_id": binding.sub_job_id, "created_at": int(record.created_at.timestamp())}
           if binding.sub_job_id is not None else {}),
        "messages": messages,
        "request": record.request,
        "response": response,
        "step_reward": 0.0,
        "reward": None,
        "meta_json": meta_json,
        "is_terminal": False,
        "is_truncated": bool(record.is_truncated),
        "is_session_completed": False,
        "is_trainable": False,
    }
