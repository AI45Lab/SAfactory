"""Manager-owned fallback lifecycle operations for unevaluated runs."""

from __future__ import annotations

from typing import Any, Dict

from evaluator.gateway_client import SessionCloseReceipt


NON_TRAJECTORY_EVENT_TYPES = {
    "gateway_session_close",
    "episode_summary",
    "evaluation_summary",
}


async def complete_latest_session_step(
    data_manager: Any,
    *,
    session_id: str,
    job_id: str,
    llm_model: str | None = None,
    receipt: SessionCloseReceipt | None = None,
) -> int:
    shard = {"sub_job_id": receipt.sub_job_id} if receipt else {}
    if receipt is not None and (receipt.job_id, receipt.session_id, receipt.model) != (
        job_id, session_id, llm_model,
    ):
        raise ValueError("Gateway close receipt does not match the session to complete")
    if receipt and receipt.target_state == "none":
        return 0
    if receipt and receipt.target_state == "found":
        flags = {"is_session_completed": True, "is_terminal": True}
        await data_manager.update_session_step_rows(
            job_id=job_id, **shard, session_id=session_id,
            record_id=receipt.record_id, updates=flags,
        )
        persisted = await data_manager.list_session_steps(
            session_id, job_id=job_id, **shard, record_id=receipt.record_id,
            columns=list(flags), checkout_latest=True,
        )
        if len(persisted) != 1 or not all(persisted[0].get(key) is True for key in flags):
            raise RuntimeError(f"Cannot verify completion of session {session_id!r}")
        return 1
    rows = await data_manager.list_session_steps(
        session_id,
        job_id=job_id,
        **shard,
        checkout_latest=True,
    )
    candidates = [
        row for row in rows
        if (not llm_model or str(row.get("llm_model") or "") == llm_model)
        and _is_trajectory_row(row)
    ]
    if not candidates:
        return 0
    latest = max(candidates, key=lambda row: (
        int(row.get("step_id") or 0),
        str(row.get("created_at") or ""),
        str(row.get("record_id") or row.get("id") or ""),
    ))
    return await data_manager.update_session_step_rows(
        job_id=job_id,
        **shard,
        record_id=str(latest.get("record_id") or latest.get("id")),
        updates={"is_session_completed": True, "is_terminal": True},
    )


def _is_trajectory_row(row: Dict[str, Any]) -> bool:
    meta_json = row.get("meta_json")
    if not isinstance(meta_json, dict):
        meta_json = {}
    return meta_json.get("event_type") not in NON_TRAJECTORY_EVENT_TYPES
