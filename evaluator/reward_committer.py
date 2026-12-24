from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections import defaultdict
from ctypes import c_float
from dataclasses import dataclass
from typing import Any

from core.data_manager.contracts import gateway_record_id
from core.data_manager.manager import DataManager
from core.data_manager.upsert_batcher import SessionStepUpsertBatcher, UnconfirmedUpsertError
from core.perf_trace import PerfTrace
from evaluator.eval_types import EvalResult, EvalStatus, to_jsonable
from evaluator.trajectory_policy import (
    NON_TRAJECTORY_EVENT_TYPES,
    metadata_from_row,
    select_reward_target,
)

log = logging.getLogger("evaluator.reward_committer")

_REWARD_FIELDS = ("step_reward", "reward", "is_terminal", "is_truncated", "is_session_completed", "eval")


@dataclass(frozen=True, slots=True)
class RewardTarget:
    step_id: int
    record_id: str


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
        self._tail_reads = asyncio.Semaphore(2)
        self._reward_batcher = None
        if self.storage_type == "cloud" and self.gateway_client is not None:
            self._reward_batcher = SessionStepUpsertBatcher(
                self._flush_cloud_reward_patches,
                batch_size=32,
                flush_interval=0.2,
                queue_size=512,
                require_confirmed_ids=True,
            )

    async def close(self) -> None:
        if self._reward_batcher is not None:
            await self._reward_batcher.close()

    async def commit(
        self,
        *,
        session_id: str,
        eval_result: EvalResult,
        sub_job_id: str | None = None,
        reward_target: RewardTarget | None = None,
    ) -> None:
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
                    sub_job_id=sub_job_id,
                    reward_target=reward_target,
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
        sub_job_id: str | None,
        reward_target: RewardTarget | None,
    ) -> None:
        truncated = eval_result.status in {
            EvalStatus.TRUNCATED,
            EvalStatus.TRUNCATED.value,
        }
        is_cloud = self.storage_type == "cloud"
        route = {"sub_job_id": sub_job_id or self.data_manager.job_id} if is_cloud else {}
        evaluation = self._build_eval_payload(session_id=session_id, eval_result=eval_result)
        reward_updates: dict[str, Any] = {
            "step_reward": eval_result.normalized_score_10,
            "reward": eval_result.normalized_score_10,
            "is_terminal": True,
            "is_truncated": truncated,
            "is_session_completed": True,
        }
        if is_cloud:
            reward_updates["eval"] = evaluation
            if self._reward_batcher is not None:
                await self._commit_cloud_reward(session_id, route["sub_job_id"], reward_updates, reward_target)
                return

        # SQLite and standalone evaluators without a Gateway use persisted targets.
        rows, target = await self._read_reward_target(session_id, route)
        log.info(
            "EVAL REWARD rows: session=%s total_rows=%d target_found=%s",
            session_id,
            len(rows),
            target is not None,
        )
        if target is None:
            summary_metadata: dict[str, Any] = {"event_type": "evaluation_summary"}
            if not is_cloud:
                summary_metadata["eval"] = evaluation
            summary = _existing_eval_summary_row(rows, session_id, is_cloud=is_cloud)
            if summary is None:
                reference = rows[-1] if rows else {}
                record_ids = await self.data_manager.upsert_session_step_rows([{
                    "record_id": str(uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        f"safactory:evaluation-summary:{self.data_manager.job_id}:{session_id}",
                    )),
                    "session_id": session_id,
                    "env_id": session_id,
                    "step_id": _next_step_id(rows),
                    "env_name": str(reference.get("env_name") or "gateway"),
                    "llm_model": str(reference.get("llm_model") or ""),
                    "group_id": str(reference.get("group_id") or ""),
                    "harness": reference.get("harness"),
                    "job_id": str(reference.get("job_id") or self.data_manager.job_id or ""),
                    "messages": [],
                    "request": None,
                    "response": "",
                    "meta_json": summary_metadata,
                    "is_trainable": False,
                    **route,
                    **reward_updates,
                }])
                recorded = len(record_ids)
            else:
                if not is_cloud:
                    reward_updates["meta_json"] = _merge_meta_json(
                        summary.get("meta_json"), summary_metadata,
                    )
                recorded = await _patch_persisted_row(
                    self.data_manager, summary, reward_updates, route,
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
        updated = await _patch_persisted_row(self.data_manager, target, reward_updates, route)
        if updated <= 0:
            raise RuntimeError(
                f"Cannot commit evaluation reward: session row was not updated for {session_id}"
            )

    async def read_latest_success_target(self, session_id: str, sub_job_id: str) -> RewardTarget | None:
        """Read one fresh Landing tail. Never retain request payloads across evaluation."""
        if not all((self.data_manager.job_id, sub_job_id, session_id, self.llm_model)):
            raise ValueError("Cloud reward lookup requires a job, sub-job, session and model")
        async with self._tail_reads:
            try:
                rows = await self.data_manager.list_session_steps(
                    session_id,
                    job_id=self.data_manager.job_id,
                    sub_job_id=sub_job_id,
                    llm_model=self.llm_model,
                    latest_first=True,
                    limit=10,
                    columns=["record_id", "step_id", "llm_model", "created_at", "meta_json"],
                    checkout_latest=True,
                )
            except Exception as exc:
                log.warning("EVAL REWARD tail query failed: session=%s error=%r", session_id, exc)
                return None
            row = select_reward_target(rows, llm_model=self.llm_model, require_http_200=True)
            if not row or not row.get("record_id") or int(row.get("step_id") or 0) <= 0:
                return None
            return RewardTarget(int(row["step_id"]), row["record_id"])

    def _record_id(self, session_id: str, step_id: int) -> str:
        return gateway_record_id(
            job_id=self.data_manager.job_id, session_id=session_id, step_id=step_id, llm_model=self.llm_model,
        )

    async def gateway_target(self, session_id: str) -> RewardTarget | None:
        try:
            step_id = await self.gateway_client.get_latest_success_step(session_id, self.llm_model)
        except Exception as exc:
            log.warning("EVAL REWARD target lookup failed: session=%s error=%r", session_id, exc)
            return None
        if type(step_id) is not int or step_id <= 0:
            return None
        return RewardTarget(step_id, self._record_id(session_id, step_id))

    async def _resolve_cloud_target(self, session_id: str, sub_job_id: str) -> RewardTarget:
        for attempt in range(self.db_read_retries + 1):
            if attempt:
                await asyncio.sleep(self.db_buffer_interval_s)
            target = await self.gateway_target(session_id)
            if target is not None:
                return target
        for attempt in range(max(1, self.db_read_retries)):
            if attempt:
                await asyncio.sleep(self.db_buffer_interval_s)
            target = await self.read_latest_success_target(session_id, sub_job_id)
            if target is not None:
                return target
        raise RuntimeError(f"Cannot commit evaluation reward: unknown Gateway target for {session_id}")

    async def _commit_cloud_reward(
        self, session_id: str, sub_job_id: str, updates: dict[str, Any], reward_target: RewardTarget | None,
    ) -> None:
        """Pin one target for all write retries, including a target recovered before evaluation."""
        assert self._reward_batcher is not None
        if not self.llm_model:
            raise ValueError("Cloud Gateway rewards require a model")
        job_id = self.data_manager.job_id
        target = reward_target or await self._resolve_cloud_target(session_id, sub_job_id)
        # Partial upsert matches only job and ID. Reject a stale or cross-session target before writing.
        if target.step_id <= 0 or target.record_id != self._record_id(session_id, target.step_id):
            raise ValueError(f"Invalid Gateway reward target for session {session_id}")
        patch = {
            "job_id": job_id,
            "sub_job_id": sub_job_id,
            "record_id": target.record_id,
            "dataset_type": "RL",
            **updates,
        }
        # Wait in the producer so a delayed Landing row never blocks the shared writer.
        for attempt in range(self.db_read_retries + 1):
            try:
                await self._reward_batcher.submit([patch])
                return
            except UnconfirmedUpsertError as exc:
                if attempt == self.db_read_retries:
                    raise RuntimeError(
                        f"Cannot commit evaluation reward: unconfirmed Gateway step {target.step_id} for {session_id}"
                    ) from exc
                log.warning(
                    "EVAL REWARD retrying unconfirmed row: session=%s step=%d attempt=%d",
                    session_id, target.step_id, attempt + 1,
                )
                await asyncio.sleep(self.db_buffer_interval_s)

    async def _flush_cloud_reward_patches(self, patches: list[dict[str, Any]]) -> list[str]:
        groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for patch in patches:
            groups[patch["job_id"], patch["sub_job_id"]].append(patch)

        confirmed = []
        for (job_id, sub_job_id), group in groups.items():
            try:
                # Gateway appends independently. Refresh this partition in the writer
                # just before patching, including on retries after a queue wait.
                rows = await self.data_manager.list_session_steps_by_record_ids(
                    job_id=job_id,
                    sub_job_id=sub_job_id,
                    record_ids=[patch["record_id"] for patch in group],
                    columns=["record_id"],
                    checkout_latest=True,
                )
                visible = {row["record_id"] for row in rows}
                ready = [patch for patch in group if patch["record_id"] in visible]
                # Missing IDs stay unconfirmed for the existing per-request retry.
                if not ready:
                    continue
                # Partial upsert returns input IDs even if a row was not updated.
                await self.data_manager.patch_session_step_rows(ready)
                confirmed.extend(await self._verify_cloud_reward_batch(job_id, sub_job_id, ready))
            except Exception:
                log.exception(
                    "EVAL REWARD batch failed: job=%s shard=%s rows=%d", job_id, sub_job_id, len(group),
                )
        return confirmed

    async def _verify_cloud_reward_batch(
        self, job_id: str, sub_job_id: str, patches: list[dict[str, Any]],
    ) -> list[str]:
        rows = await self.data_manager.list_session_steps_by_record_ids(
            job_id=job_id,
            sub_job_id=sub_job_id,
            record_ids=[patch["record_id"] for patch in patches],
            columns=["record_id", *_REWARD_FIELDS],
            checkout_latest=True,
        )
        by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            by_id[row["record_id"]].append(row)

        confirmed = []
        for patch in patches:
            matches = by_id[patch["record_id"]]
            if len(matches) != 1:
                continue
            if _matches_cloud_reward(matches[0], patch):
                confirmed.append(patch["record_id"])
        return confirmed

    async def _read_reward_target(
        self,
        session_id: str,
        route: dict[str, str],
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        use_gateway_target = self.gateway_client is not None and bool(self.llm_model)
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
            columns.extend(["dataset_type", "sub_job_id", "harness"])
        target_step_id: int | None = None
        if use_gateway_target:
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
                    step_id=target_step_id,
                    llm_model=self.llm_model,
                    columns=columns,
                    checkout_latest=True,
                    **route,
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
                        step_id=target_step_id,
                        llm_model=self.llm_model,
                        columns=[*columns, "messages", "response"],
                        checkout_latest=True,
                        **route,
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

        rows = await self.data_manager.list_session_steps(
            session_id,
            job_id=self.data_manager.job_id,
            columns=columns,
            checkout_latest=True,
            **route,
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
                columns=[*columns, "messages", "response"],
                checkout_latest=True,
                **route,
            )
            target = select_reward_target(
                rows,
                llm_model=self.llm_model if use_gateway_target else None,
                require_http_200=use_gateway_target,
            )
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


def _matches_cloud_reward(row: dict[str, Any], patch: dict[str, Any]) -> bool:
    for field in _REWARD_FIELDS:
        value, expected = row.get(field), patch[field]
        if value == expected:
            continue
        # Landing stores the score columns as float32. The JSON eval retains full precision.
        if field not in ("step_reward", "reward") or value != c_float(expected).value:
            return False
    return True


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
    route: dict[str, str],
) -> int:
    record_id = str(row.get("record_id") or row.get("id") or "")
    job_id = str(row.get("job_id") or data_manager.job_id or "")
    patch = {
        "job_id": job_id,
        "record_id": record_id,
        "dataset_type": str(row.get("dataset_type") or "RL"),
        **route,
        **updates,
    }
    await data_manager.patch_session_step_rows([patch])
    persisted = await data_manager.list_session_steps(
        str(row.get("session_id") or ""),
        job_id=job_id,
        record_id=record_id,
        columns=["record_id", *updates.keys()],
        checkout_latest=True,
        **route,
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
