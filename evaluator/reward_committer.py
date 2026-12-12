from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import Any

from core.data_manager.manager import DataManager
from core.perf_trace import PerfTrace
from evaluator.eval_types import EvalResult, EvalStatus, to_jsonable
from evaluator.gateway_client import SessionCloseReceipt
from evaluator.trajectory_policy import (
    NON_TRAJECTORY_EVENT_TYPES,
    metadata_from_row,
    select_reward_target,
)

log = logging.getLogger("evaluator.reward_committer")


class RewardCommitter:
    def __init__(
        self,
        *,
        db_url: str,
        storage_type: str = "sqlite",
        data_manager: Any | None = None,
        gateway_client: Any | None = None,
        llm_model: str = "",
        db_read_retries: int = 3,
        db_buffer_interval_s: float = 10.0,
    ) -> None:
        self.storage_type = str(storage_type or "sqlite").strip().lower()
        if self.storage_type not in {"sqlite", "cloud"}:
            raise ValueError(f"RewardCommitter does not support storage type {storage_type!r}")
        self._owns_data_manager = data_manager is None
        if data_manager is None:
            if self.storage_type == "cloud":
                raise ValueError("RewardCommitter cloud mode requires a data manager")
            data_manager = DataManager(job_id="", storage_type="sqlite", db_url=db_url)
        self.data_manager = data_manager
        self.gateway_client = gateway_client
        self.llm_model = str(llm_model or "")
        self.db_read_retries = max(0, int(db_read_retries))
        self.db_buffer_interval_s = max(0.0, float(db_buffer_interval_s))

    async def commit(
        self,
        *,
        session_id: str,
        eval_result: EvalResult,
        receipt: SessionCloseReceipt | None = None,
    ) -> None:
        if receipt is not None and (
            self.storage_type != "cloud" or receipt.job_id != self.data_manager.job_id
            or receipt.session_id != session_id or receipt.model != self.llm_model
            or eval_result.session_id != session_id
        ):
            raise ValueError("Reward target and evaluation belong to different sessions or models")
        if eval_result.status not in {
            EvalStatus.SUCCEEDED,
            EvalStatus.SUCCEEDED.value,
            EvalStatus.TRUNCATED,
            EvalStatus.TRUNCATED.value,
        }:
            raise ValueError(
                f"cannot commit reward for evaluation status {eval_result.status!r}"
            )
        trace = PerfTrace(
            "evaluator.reward_commit",
            logger=log,
            context={
                "session_id": session_id,
                "score": eval_result.normalized_score_10,
                "status": eval_result.status,
                "storage_type": self.storage_type,
            },
        )
        log.info(
            "EVAL REWARD commit start: session=%s score=%.4f status=%s storage=%s db=%s",
            session_id,
            eval_result.normalized_score_10,
            eval_result.status,
            self.storage_type,
            None,
        )
        try:
            init = getattr(self.data_manager, "init", None)
            if callable(init):
                await init()
            with trace.span("data_manager_commit"):
                await self._commit_data_manager(
                    session_id=session_id,
                    eval_result=eval_result,
                    receipt=receipt,
                )
            log.info(
                "EVAL REWARD commit complete: session=%s score=%.4f",
                session_id,
                eval_result.normalized_score_10,
            )
            trace.emit_summary(status="success")
        except Exception as exc:
            trace.emit_summary(status="failed", error_type=type(exc).__name__, error=str(exc))
            raise
        finally:
            if self._owns_data_manager:
                await self.data_manager.close()

    async def _commit_data_manager(
        self,
        *,
        session_id: str,
        eval_result: EvalResult,
        receipt: SessionCloseReceipt | None,
    ) -> None:
        truncated = eval_result.status in {
            EvalStatus.TRUNCATED,
            EvalStatus.TRUNCATED.value,
        }
        shard = {"sub_job_id": receipt.sub_job_id} if receipt else {}
        summary_id = str(uuid.uuid5(
            uuid.NAMESPACE_URL, f"safactory:evaluation-summary:{self.data_manager.job_id}:{session_id}",
        ))
        if receipt and receipt.target_state != "legacy":
            rows, target = await self._target_from_receipt(receipt, summary_id)
        else:
            rows, target = await self._read_reward_target(session_id, **shard)
        log.info(
            "EVAL REWARD rows: session=%s total_rows=%d target_found=%s",
            session_id,
            len(rows),
            target is not None,
        )
        evaluation = self._build_eval_payload(session_id=session_id, eval_result=eval_result)
        is_cloud = self.storage_type == "cloud"
        reward_updates: dict[str, Any] = {
            "step_reward": eval_result.normalized_score_10,
            "reward": eval_result.normalized_score_10,
            "is_terminal": True,
            "is_truncated": truncated,
            "is_session_completed": True,
        }
        if is_cloud:
            reward_updates["eval"] = evaluation

        if target is None:
            summary_metadata: dict[str, Any] = {"event_type": "evaluation_summary"}
            if not is_cloud:
                summary_metadata["eval"] = evaluation
            summary = _existing_eval_summary_row(rows, session_id, is_cloud=is_cloud)
            if summary is None:
                reference = rows[-1] if rows else {}
                summary_row = {
                    "record_id": summary_id,
                    **shard,
                    "session_id": session_id,
                    "env_id": session_id,
                    "step_id": _next_step_id(rows),
                    "env_name": str(reference.get("env_name") or "gateway"),
                    "llm_model": receipt.model if receipt else str(reference.get("llm_model") or ""),
                    "group_id": str(reference.get("group_id") or ""),
                    "job_id": str(reference.get("job_id") or self.data_manager.job_id or ""),
                    "messages": [],
                    "request": None,
                    "response": "",
                    "meta_json": summary_metadata,
                    "is_trainable": False,
                    **reward_updates,
                }
                if receipt:
                    summary_row["created_at"] = await self._summary_created_at(receipt)
                record_ids = await self.data_manager.upsert_session_step_rows([summary_row])
                recorded = (
                    await _verify_reward(self.data_manager, summary_row, reward_updates)
                    if receipt else len(record_ids)
                )
            else:
                if not is_cloud:
                    reward_updates["meta_json"] = _merge_meta_json(
                        summary.get("meta_json"), summary_metadata,
                    )
                recorded = await _patch_persisted_row(
                    self.data_manager, summary, reward_updates,
                )
            if recorded <= 0:
                raise RuntimeError(
                    "Cannot commit evaluation reward: evaluation summary "
                    f"was not persisted for {session_id}"
                )
            log.info(
                "EVAL REWARD summary persisted: session=%s step_id=%d",
                session_id,
                _next_step_id(rows) if summary is None else int(summary.get("step_id") or 0),
            )
            return

        if not is_cloud:
            reward_updates["meta_json"] = _merge_meta_json(target.get("meta_json"), {"eval": evaluation})
        updated = await _patch_persisted_row(self.data_manager, target, reward_updates)
        if updated <= 0:
            raise RuntimeError(
                f"Cannot commit evaluation reward: session row was not updated for {session_id}"
            )

    async def _summary_created_at(self, receipt: SessionCloseReceipt) -> int:
        if receipt.closed_at is not None:
            return receipt.closed_at
        # Older gateways omit the close time. The persisted environment time
        # remains stable even if the acknowledgement of the first write is lost.
        envs = await self.data_manager.list_environment_rows(
            job_id=receipt.job_id, env_id=receipt.session_id, limit=2,
        )
        if len(envs) != 1 or not envs[0].get("created_at"):
            raise RuntimeError(f"Missing stable timestamp for evaluation summary {receipt.session_id}")
        return int(envs[0]["created_at"])

    async def _target_from_receipt(
        self, receipt: SessionCloseReceipt, summary_id: str,
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        scope = dict(session_id=receipt.session_id, job_id=receipt.job_id, sub_job_id=receipt.sub_job_id)
        if receipt.target_state == "found":
            # Gateway writes through a separate client. Refresh this shard before
            # the partial upsert, which silently skips keys absent from its snapshot.
            rows = await self.data_manager.list_session_steps(
                **scope, record_id=receipt.record_id, columns=["record_id"], checkout_latest=True,
            )
            if len(rows) != 1 or rows[0].get("record_id") != receipt.record_id:
                raise RuntimeError(
                    "Cannot commit evaluation reward: latest snapshot has no unique matching "
                    f"Gateway target for session {receipt.session_id}, record_id={receipt.record_id}"
                )
            return rows, {
                **scope, "record_id": receipt.record_id, "step_id": receipt.step_id, "llm_model": receipt.model,
            }
        # A retry must patch the original summary, even if its acknowledgement was lost.
        existing = await self.data_manager.list_session_steps(
            **scope, record_id=summary_id, checkout_latest=True,
            columns=["record_id", "step_id", "session_id", "job_id", "sub_job_id", "meta_json"],
        )
        if existing:
            if len(existing) != 1 or _existing_eval_summary_row(existing, receipt.session_id, is_cloud=True) is None:
                raise RuntimeError(f"Conflicting evaluation summary for {receipt.session_id}")
            return existing, None
        latest = await self.data_manager.list_session_steps(
            **scope, limit=1, latest_first=True, checkout_latest=True,
            columns=["step_id", "llm_model", "env_name", "group_id"],
        )
        return latest, None

    async def _read_reward_target(
        self,
        session_id: str,
        *, sub_job_id: str | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        shard = {"sub_job_id": sub_job_id} if sub_job_id else {}
        use_gateway_target = bool(self.llm_model) and (sub_job_id is not None or self.gateway_client is not None)
        columns = [
            "record_id",
            "session_id",
            "step_id",
            "env_name",
            "llm_model",
            "group_id",
            "job_id",
            "created_at",
            "meta_json",
        ]
        if self.storage_type == "cloud":
            columns.append("dataset_type")
        if sub_job_id:
            columns.append("sub_job_id")
        target_step_id: int | None = None
        if use_gateway_target and sub_job_id is None:
            try:
                target_step_id = await self.gateway_client.get_latest_success_step(
                    session_id,
                    self.llm_model,
                )
            except Exception as exc:
                log.warning(
                    "EVAL REWARD gateway target lookup failed; using DB fallback: session=%s model=%s error=%s",
                    session_id,
                    self.llm_model,
                    exc,
                )

        rows: list[dict[str, Any]] = []
        if target_step_id is not None:
            for attempt in range(self.db_read_retries + 1):
                rows = await self.data_manager.list_session_steps(
                    session_id,
                    job_id=self.data_manager.job_id,
                    **shard,
                    step_id=target_step_id,
                    llm_model=self.llm_model,
                    columns=columns,
                    checkout_latest=True,
                )
                target = select_reward_target(
                    rows,
                    require_http_200=True,
                )
                if target is not None:
                    return rows, target
                if any(
                    not metadata_from_row(row).get("synthetic_stop")
                    and metadata_from_row(row).get("event_type")
                    not in NON_TRAJECTORY_EVENT_TYPES | {"gateway_inference"}
                    for row in rows
                ):
                    rows = await self.data_manager.list_session_steps(
                        session_id,
                        job_id=self.data_manager.job_id,
                        **shard,
                        step_id=target_step_id,
                        llm_model=self.llm_model,
                        columns=[*columns, "messages", "response"],
                        checkout_latest=True,
                    )
                    target = select_reward_target(rows, require_http_200=True)
                    if target is not None:
                        return rows, target
                if attempt < self.db_read_retries:
                    await asyncio.sleep(self.db_buffer_interval_s)
            log.warning(
                "EVAL REWARD gateway target not visible after retries: "
                "session=%s model=%s step_id=%s retries=%d",
                session_id,
                self.llm_model,
                target_step_id,
                self.db_read_retries,
            )
            raise RuntimeError(
                "Cannot commit evaluation reward: Gateway target step "
                f"{target_step_id} is not visible for session {session_id}"
            )

        # A drained legacy split receipt has no exact target. The parent/shard
        # store is authoritative, including after gateway cache loss.
        window = {"latest_first": True, "limit": 10000} if sub_job_id else {}
        rows = await self.data_manager.list_session_steps(
            session_id,
            job_id=self.data_manager.job_id,
            **shard,
            **window,
            columns=columns,
            checkout_latest=True,
        )
        target = select_reward_target(
            rows,
            llm_model=self.llm_model if use_gateway_target else None,
            require_http_200=use_gateway_target,
        )
        if target is None and any(
            not metadata_from_row(row).get("synthetic_stop")
            and metadata_from_row(row).get("event_type")
            not in NON_TRAJECTORY_EVENT_TYPES | {"gateway_inference"}
            for row in rows
        ):
            rows = await self.data_manager.list_session_steps(
                session_id,
                job_id=self.data_manager.job_id,
                **shard,
                **window,
                columns=[*columns, "messages", "response"],
                checkout_latest=True,
            )
            target = select_reward_target(
                rows,
                llm_model=self.llm_model if use_gateway_target else None,
                require_http_200=use_gateway_target,
            )
        if sub_job_id and target is None and len(rows) >= window["limit"]:
            raise RuntimeError(f"Legacy Gateway target is ambiguous for session {session_id!r}")
        return rows, target

    def _build_eval_payload(self, *, session_id: str, eval_result: EvalResult) -> dict[str, Any]:
        artifacts = eval_result.artifacts if isinstance(eval_result.artifacts, dict) else {}
        # The rule evaluator exposes [GRADE] per-check results at
        # artifacts.grade; the truncated path in simulation_worker passes only
        # artifacts.metrics, so fall back to the raw runner metrics.
        grade = artifacts.get("grade")
        if grade is None:
            metrics = artifacts.get("metrics")
            if isinstance(metrics, dict):
                grade = metrics.get("grade")
        payload: dict[str, Any] = {
            "session_id": session_id,
            "status": to_jsonable(eval_result.status),
            "normalized_score_10": eval_result.normalized_score_10,
            "reason": eval_result.reason,
            "result": to_jsonable(eval_result),
        }
        if grade is not None:
            payload["grade"] = to_jsonable(grade)
        return payload


def _merge_meta_json(existing: Any, new_metadata: dict[str, Any]) -> str:
    existing_obj = _load_meta_json(existing)
    existing_obj.update(new_metadata)
    return json.dumps(existing_obj, ensure_ascii=False)


def _existing_eval_summary_row(
    rows: list[dict[str, Any]], session_id: str, *, is_cloud: bool,
) -> dict[str, Any] | None:
    for row in reversed(rows):
        meta_json = metadata_from_row(row)
        if meta_json.get("event_type") != "evaluation_summary":
            continue
        if is_cloud:
            return row
        eval_metadata = meta_json.get("eval")
        if isinstance(eval_metadata, dict) and eval_metadata.get("session_id") == session_id:
            return row
    return None


def _next_step_id(rows: list[dict[str, Any]]) -> int:
    if not rows:
        return 0
    return max(int(row["step_id"] or 0) for row in rows) + 1


def _load_meta_json(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    if not value:
        return {}
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError("meta_json must contain a JSON object")
    return parsed


async def _patch_persisted_row(
    data_manager: Any,
    row: dict[str, Any],
    updates: dict[str, Any],
) -> int:
    record_id = str(row.get("record_id") or row.get("id") or "")
    job_id = str(row.get("job_id") or data_manager.job_id or "")
    shard = {"sub_job_id": row["sub_job_id"]} if row.get("sub_job_id") else {}
    patch = {
        "job_id": job_id,
        **shard,
        "record_id": record_id,
        "dataset_type": str(row.get("dataset_type") or "RL"),
        **updates,
    }
    await data_manager.patch_session_step_rows([patch])
    return await _verify_reward(data_manager, row, updates)


async def _verify_reward(
    data_manager: Any, row: dict[str, Any], updates: dict[str, Any],
) -> int:
    persisted = await data_manager.list_session_steps(
        str(row.get("session_id") or ""),
        job_id=str(row.get("job_id") or data_manager.job_id),
        **({"sub_job_id": row["sub_job_id"]} if row.get("sub_job_id") else {}),
        record_id=str(row.get("record_id") or row["id"]),
        columns=["record_id", *updates.keys()],
        checkout_latest=True,
    )
    if len(persisted) != 1:
        return 0
    actual = persisted[0]
    for field, expected in updates.items():
        value = actual.get(field)
        if field == "meta_json":
            if _load_meta_json(value) != _load_meta_json(expected):
                return 0
        elif value != expected:
            return 0
    return 1
