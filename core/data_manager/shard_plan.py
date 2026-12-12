"""Immutable Cloud landing shard assignments for a single simulation job."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

from core.runtime_metadata import SAFACTORY_INTERNAL_ENV_KEY

log = logging.getLogger(__name__)
RESUME_BATCH_SIZE = 100


def shard_sizes(total: int, target: int) -> list[int]:
    """Return session counts in dispatch order; an empty list means unsplit."""
    if target <= 0 or total < 0:
        raise ValueError("sub-job size must be positive and session count nonnegative")
    if total <= target:
        return []
    if total <= 128 * target:
        whole, tail = divmod(total, target)
        return [target] * whole + ([tail] if tail else [])
    size, extra = divmod(total, 128)
    return [size + 1] * extra + [size] * (128 - extra)


def _shard_ids(job_id: str, count: int) -> list[str]:
    # The optional Cloud SDK is needed only when the plan actually splits.
    from wt_sdk import plan_shards

    return plan_shards(job_id, count)


def _with_binding(row: dict[str, Any], shard: str, owner: str) -> dict[str, Any]:
    params = dict(row["env_params"])
    params[SAFACTORY_INTERNAL_ENV_KEY] = {
        **params.get(SAFACTORY_INTERNAL_ENV_KEY, {}),
        "sub_job_id": shard,
        "gateway_owner_id": owner,
    }
    return {**row, "env_params": params}


class JobShardPlan:
    """Launcher-owned manifest. Hold the job directory lock until workers stop."""

    def __init__(self, path: Path, job_id: str, gateway_owner: Callable[[], Awaitable[str]]):
        self.path = path
        self.job_id = job_id
        self.gateway_owner = gateway_owner
        self.active = False
        self.previously_ready = False
        self.bindings: dict[str, tuple[str, str]] = {}
        self._dir_fd: int | None = None

    @property
    def exists(self) -> bool:
        return self.path.is_file() or self.path.with_suffix(".pending").is_file()

    def acquire(self) -> None:
        import fcntl

        if self._dir_fd is not None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path.parent, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            raise RuntimeError(f"cannot exclusively lock shard plan {self.path}") from exc
        self._dir_fd = fd

    def close(self) -> None:
        if self._dir_fd is not None:
            os.close(self._dir_fd)
            self._dir_fd = None
        self.active = False
        self.bindings.clear()

    def _persist(self, payload: dict[str, Any]) -> None:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent, delete=False) as stream:
            temp = Path(stream.name)
            try:
                json.dump(payload, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                stream.flush()
                os.fsync(stream.fileno())
                # Publish the entire immutable plan with its phase. A crash between
                # links still leaves everything needed to finish publishing it.
                os.link(temp, self.path.with_suffix(".pending"))
                os.fsync(self._dir_fd)
                os.link(temp, self.path)
                os.fsync(self._dir_fd)
            finally:
                temp.unlink(missing_ok=True)

    async def _load_or_create(self, rows: list[dict] | None, target: int | None) -> dict:
        pending = self.path.with_suffix(".pending")
        if rows is None:
            if pending.exists() == self.previously_ready:
                raise RuntimeError(f"missing or conflicting shard registration phase for {self.path}")
            if not self.path.exists() and pending.is_file():
                os.link(pending, self.path)
                os.fsync(self._dir_fd)
            with self.path.open(encoding="utf-8") as stream:
                plan = json.load(stream)
            if plan["version"] != 1 or plan["job_id"] != self.job_id:
                raise ValueError(f"shard plan version or parent ID mismatch: {self.path}")
            if target is not None and target != plan["target"]:
                raise ValueError("--sub-job-size conflicts with the persisted shard plan")
            return plan
        if self.exists or self.previously_ready:
            raise RuntimeError(f"shard plan already exists for {self.job_id}; use --resume")
        if target is None:
            raise ValueError("a new shard plan requires --sub-job-size")
        sizes = shard_sizes(len(rows), target)
        shards = _shard_ids(self.job_id, len(sizes))
        owner = await self.gateway_owner()
        assigned = []
        for shard, size in zip(shards, sizes, strict=True):
            start = len(assigned)
            assigned.extend(_with_binding(row, shard, owner) for row in rows[start:start + size])
        return dict(version=1, job_id=self.job_id, target=target, shards=shards, rows=assigned)

    def _validate_plan(self, plan: dict) -> None:
        shards, planned = plan["shards"], plan["rows"]
        sizes = shard_sizes(len(planned), plan["target"])
        if (not sizes or len(shards) != len(sizes) or len(set(shards)) != len(shards)
                or not all(s.startswith(f"{self.job_id}#") for s in shards)):
            raise ValueError("invalid shards in job plan")
        expected_shards = (s for s, size in zip(shards, sizes) for _ in range(size))
        for row, expected in zip(planned, expected_shards, strict=True):
            env_id = row["env_id"]
            binding = row["env_params"][SAFACTORY_INTERNAL_ENV_KEY]
            if (not env_id or env_id in self.bindings or row["job_id"] != self.job_id
                    or binding.get("sub_job_id") != expected or not binding.get("gateway_owner_id")):
                raise ValueError(f"invalid session assignment in shard plan: {env_id!r}")
            self.bindings[env_id] = expected, binding["gateway_owner_id"]

    async def _registered_sessions(self, manager: Any, shards: list[str], planned: dict[str, dict]) -> set[str]:
        seen = set()
        for row in await manager.list_environment_rows(job_id=self.job_id):
            env_id = row["env_id"]
            if not self.previously_ready and row.get("finished"):
                raise RuntimeError(f"finished environment found before registration completed: {env_id}")
            binding = (row.get("env_params") or {}).get(SAFACTORY_INTERNAL_ENV_KEY, {})
            expected = self.bindings.get(env_id)
            owner = binding.get("gateway_owner_id")
            if (row.get("job_id") != self.job_id or expected is None or env_id in seen
                    or row.get("sub_job_ids") != shards or binding.get("sub_job_id") != expected[0]
                    or not isinstance(owner, str) or not owner
                    or (not self.previously_ready and owner != expected[1])):
                raise RuntimeError(f"persisted environment differs from shard plan: {env_id}")
            original = _with_binding(planned[env_id], expected[0], owner)
            if any(row.get(key) != original[key] for key in ("env_name", "group_id", "image", "env_params")):
                raise RuntimeError(f"persisted environment configuration changed: {env_id}")
            seen.add(env_id)
            self.bindings[env_id] = expected[0], owner
        return seen

    async def register(
        self, manager: Any, *, rows: list[dict] | None, target: int | None, batch_size: int,
    ) -> None:
        """Create once, or resume registration from the original rows and bindings."""
        self.acquire()
        ready = self.path.with_suffix(".ready")
        self.previously_ready = ready.is_file()
        plan = await self._load_or_create(rows, target)
        self._validate_plan(plan)
        shards = plan["shards"]
        if not self.previously_ready:
            await manager.assert_landing_empty(self.job_id, [self.job_id, *shards])
        if rows is not None:
            self._persist(plan)

        planned = {row["env_id"]: row for row in plan["rows"]}
        registered = await manager.get_sub_job_ids(self.job_id)
        if registered is not None and registered != shards:
            raise RuntimeError(f"registered shard list differs from {self.path}")
        seen = await self._registered_sessions(manager, shards, planned)
        missing = [row for env_id, row in planned.items() if env_id not in seen]
        if self.previously_ready and (missing or registered != shards):
            raise RuntimeError("a registered environment or shard is missing from the running job")
        for start in range(0, len(missing), batch_size):
            batch = [{**row, "sub_job_ids": shards} for row in missing[start:start + batch_size]]
            inserted = await manager.insert_environment_rows(batch)
            if inserted != [row["env_id"] for row in batch]:
                raise RuntimeError("environment registration returned different session IDs")
        if missing:
            registered = await manager.get_sub_job_ids(self.job_id)
            if await self._registered_sessions(manager, shards, planned) != self.bindings.keys():
                raise RuntimeError("could not verify all registered session bindings")
        if registered != shards:
            raise RuntimeError("could not verify registered sub_job_ids")
        if not self.previously_ready:
            self.path.with_suffix(".pending").rename(ready)
            os.fsync(self._dir_fd)
        self.active = True

    async def resume_batches(
        self, manager: Any, session_ids: list[str], owner: str,
    ) -> AsyncIterator[list[dict[str, Any]]]:
        """Yield only verified rows from the preflight list, in physical ID order."""
        for start in range(0, len(session_ids), RESUME_BATCH_SIZE):
            batch = session_ids[start:start + RESUME_BATCH_SIZE]
            ready, rebound = await self._rebind_batch(manager, batch, owner)
            log.info("Resume Gateway binding: job_id=%s processed=%d/%d rebound=%d ready=%d",
                     self.job_id, start + len(batch), len(session_ids), rebound, len(ready))
            if ready:
                yield ready

    async def rebind_owner(self, manager: Any, session_ids: list[str], owner: str) -> None:
        """Complete recovery eagerly for callers that do not consume scheduler batches."""
        async for _ in self.resume_batches(manager, session_ids, owner):
            pass

    async def _rebind_batch(
        self, manager: Any, session_ids: list[str], owner: str,
    ) -> tuple[list[dict[str, Any]], int]:
        """Rebind one batch after cleanup. A successful group may close rows during recovery."""
        if manager.job_id != self.job_id or not owner:
            raise ValueError("invalid job or Gateway owner for split session recovery")
        rows = await manager.list_environment_rows_by_ids(session_ids)
        changed = []
        for row in rows:
            sid = row["env_id"]
            if row["finished"]:
                continue
            shard, previous_owner = self.bindings[sid]
            binding = row["env_params"][SAFACTORY_INTERNAL_ENV_KEY]
            if binding.get("sub_job_id") != shard or binding.get("gateway_owner_id") != previous_owner:
                raise RuntimeError(f"environment binding changed during recovery: {sid}")
            if previous_owner != owner:
                changed.append(row)

        rebound = 0
        if changed:
            await manager.update_environment_owners(changed, owner)
            verified = await manager.list_environment_rows_by_ids(session_ids)
            for original, row in zip(rows, verified, strict=True):
                sid = row["env_id"]
                expected = _with_binding(original, self.bindings[sid][0], owner)
                if (sid != original["env_id"] or row["id"] != original["id"]
                        or (not row["finished"] and row["env_params"] != expected["env_params"])):
                    raise RuntimeError(f"could not verify new Gateway owner for session {sid}")
            # Publish bindings only after the entire batch passes verification.
            for row in verified:
                sid = row["env_id"]
                if not row["finished"] and self.bindings[sid][1] != owner:
                    self.bindings[sid] = self.bindings[sid][0], owner
                    rebound += 1
            rows = verified

        return [row for row in rows if not row["finished"]], rebound
