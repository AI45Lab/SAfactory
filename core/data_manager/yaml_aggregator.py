"""Load environment YAML and synchronize it through :class:`DataManager`."""

from __future__ import annotations

import asyncio
import logging
import math
import os
import uuid
from collections import defaultdict, deque
from itertools import chain
from pathlib import Path
from typing import Any, Dict, List, Union

from core.runtime_metadata import SAFACTORY_INTERNAL_ENV_KEY

from .load_yaml import load_yaml_configs

log = logging.getLogger("yaml_aggregator")

_insert_tasks: dict[str, asyncio.Task[None]] = {}
_RESUME_CLEANUP_BATCH_SIZE = 100


def is_job_db_processing_done(job_id: str) -> bool:
    task = _insert_tasks.get(job_id)
    return task is None or task.done()


async def _do_bulk_insert(
    data_manager: Any,
    rows: deque[Dict[str, Any]],
    batch_size: int,
    submitted: int,
    sub_job_size: int | None,
) -> None:
    """Submit follow-up batches in order, releasing rows as each batch completes."""
    total = submitted + len(rows)
    batch_size_raw = os.environ.get("AIEVOBOX_SQLITE_BULK_INSERT_BATCH_SIZE")
    pause_raw = os.environ.get("AIEVOBOX_SQLITE_BULK_INSERT_PAUSE_S")
    try:
        batch_size = max(1, int(batch_size_raw or batch_size))
    except (TypeError, ValueError):
        log.warning("Invalid bulk insert batch size %r; using %d", batch_size_raw, batch_size)
        batch_size = max(1, int(batch_size))
    try:
        pause_s = max(0.0, float(pause_raw or 0.0))
    except (TypeError, ValueError):
        log.warning("Invalid bulk insert pause %r; using 0.0", pause_raw)
        pause_s = 0.0

    while rows:
        count = min(batch_size, len(rows))
        if sub_job_size:
            count = min(count, sub_job_size - submitted % sub_job_size)
        await data_manager.insert_environment_rows([rows.popleft() for _ in range(count)])
        submitted += count
        log.debug("Environment sync progress: %d/%d", submitted, total)
        if pause_s and rows:
            await asyncio.sleep(pause_s)


async def wait_for_pending_inserts(job_id: str | None = None) -> None:
    """Propagate producer errors before the launcher reports completion."""
    jobs = list(_insert_tasks) if job_id is None else [job_id]
    for key in jobs:
        task = _insert_tasks.get(key)
        if task is not None:
            try:
                await task
            finally:
                _insert_tasks.pop(key, None)


def iter_child_yaml_files(env_root: Path):
    if not env_root.is_dir():
        raise ValueError(f"env root {env_root} is not a directory")
    for subdir in sorted(env_root.iterdir()):
        if not subdir.is_dir() or subdir.name.startswith("__"):
            continue
        for path in sorted(subdir.iterdir()):
            if path.is_file() and path.suffix.lower() in (".yaml", ".yml"):
                yield path


def _resolve_env_config_path(
    *,
    env_config: Union[str, Path],
    env_root: Union[str, Path] = "env",
) -> Path:
    root = Path(env_root)
    path = Path(env_config)
    if not path.is_absolute() and not path.exists() and (root / path).exists():
        path = root / path
    if not path.is_file():
        raise ValueError(f"env_config must be an existing yaml file, got: {path}")
    if path.suffix.lower() not in (".yaml", ".yml"):
        raise ValueError(f"env_config must be a .yaml/.yml file, got: {path}")
    return path


def all_env_yaml_load(
    env_root: Union[str, Path] = "env",
    *,
    env_config: Union[str, Path, None] = None,
) -> List[Dict]:
    yaml_config_list: List[Dict] = []
    root = Path(env_root)
    if env_config:
        yaml_path = _resolve_env_config_path(env_config=env_config, env_root=root)
        yaml_config_list.extend(load_yaml_configs(str(yaml_path)) or [])
        return yaml_config_list
    for yaml_path in iter_child_yaml_files(root):
        try:
            yaml_config_list.extend(load_yaml_configs(str(yaml_path)) or [])
        except Exception as exc:
            log.warning("[SKIP] Failed to parse yaml file: %s -> %s", yaml_path, exc)
    return yaml_config_list


async def sync_configs_to_db(
    data_manager: Any,
    yaml_configs: List[Dict],
    storage_type: str,
    startup_submit_count: int = 100,
    followup_submit_batch: int = 100,
    *,
    rebuild_table: bool = False,
    resume: bool = False,
    repeat_dataset_sequence: bool = False,
    sub_job_size: int | None = None,
) -> List[Dict[str, Any]]:
    """Synchronize configs without leaking a connection or backend client."""
    if storage_type not in {"sqlite", "cloud"}:
        raise ValueError(f"Unknown storage type: {storage_type}")
    if rebuild_table and resume:
        raise ValueError("--rebuild-table and --resume cannot be used together")

    job_id = str(data_manager.job_id or "").strip()
    if resume and not job_id:
        raise ValueError("resume requires an explicit job_id")
    await data_manager.init()
    existing = await data_manager.list_environment_refs(job_id=job_id, limit=1)
    if resume:
        if not existing:
            raise RuntimeError(
                f"cannot resume job_id={job_id!r}: no existing environment rows found"
            )

        unfinished = await data_manager.list_environment_refs(
            job_id=job_id,
            finished=False,
            is_deleted=False,
        )

        log.info(
            "Resume environment preflight: job_id=%s unfinished=%d; "
            "finished environments will be skipped",
            job_id,
            len(unfinished),
        )
        return unfinished
    if existing and not rebuild_table:
        raise RuntimeError(
            f"job_id={job_id!r} already exists; use --resume to continue it "
            "or --rebuild-table to start it over"
        )

    rows = _expand_environment_rows(
        job_id, yaml_configs, repeat_dataset_sequence=repeat_dataset_sequence
    )
    startup_count = max(0, int(startup_submit_count))
    shards = None
    if storage_type == "cloud":
        size = sub_job_size or len(rows)
        if len(rows) > size:
            from wt_sdk import plan_shards

            shards = plan_shards(job_id, math.ceil(len(rows) / size))
            startup_count = min(max(1, startup_count), size)

        # Assign only after replica/epoch ordering is final. Replicas share nested params.
        for index, row in enumerate(rows):
            params = row["env_params"]
            params[SAFACTORY_INTERNAL_ENV_KEY] = {
                **params.get(SAFACTORY_INTERNAL_ENV_KEY, {}),
                "sub_job_id": shards[index // size] if shards else job_id,
            }
            if shards:
                row["sub_job_ids"] = shards

    if existing:
        await data_manager.delete_job_rows(job_id)

    first_batch = rows[:startup_count]
    if first_batch:
        await data_manager.insert_environment_rows(first_batch)
    if shards and await data_manager.get_sub_job_ids(job_id) != shards:
        raise RuntimeError(f"Sub job registration mismatch for job_id={job_id!r}")

    del rows[:startup_count]
    if rows:
        _insert_tasks[job_id] = asyncio.create_task(
            _do_bulk_insert(
                data_manager, deque(rows), followup_submit_batch, len(first_batch), sub_job_size,
            ),
            name=f"{storage_type}-env-sync:{job_id}",
        )
    log.debug(
        "Environment sync scheduled: initial=%d remaining=%d job_id=%s",
        len(first_batch), len(rows), job_id,
    )
    return []


async def delete_resume_session_steps(
    data_manager: Any,
    *,
    job_id: str,
    environment_rows: List[Dict[str, Any]],
) -> int:
    """Count and delete unfinished-session trajectories in bounded batches."""
    deleted_steps = 0
    batch_number = 0
    for index in range(0, len(environment_rows), _RESUME_CLEANUP_BATCH_SIZE):
        batch = environment_rows[index:index + _RESUME_CLEANUP_BATCH_SIZE]
        session_ids = list(dict.fromkeys(
            str(row.get("env_id") or "").strip()
            for row in batch
            if str(row.get("env_id") or "").strip()
        ))
        if not session_ids:
            continue
        batch_number += 1
        deleted = await data_manager.delete_session_step_rows(
            job_id=job_id,
            session_ids=session_ids,
        )
        deleted_steps += deleted
        log.info(
            "Resume trajectory cleanup batch: job_id=%s batch=%d sessions=%d rows=%d",
            job_id,
            batch_number,
            len(session_ids),
            deleted,
        )
    log.info(
        "Resume trajectory cleanup completed: job_id=%s sessions=%d rows=%d",
        job_id,
        len(environment_rows),
        deleted_steps,
    )
    return deleted_steps


def _expand_environment_rows(
    job_id: str, yaml_configs: List[Dict], *, repeat_dataset_sequence: bool = False
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    replica_rounds: dict[int, list[Dict[str, Any]]] = defaultdict(list)
    for index, config in enumerate(yaml_configs, start=1):
        env_name = str(config["env_name"]).strip()
        env_params = config.get("env_params") or {}
        image = config.get("env_image") or ""
        env_num = config.get("env_num", 1)
        task_idx = config.get("task_idx", 1)
        if not isinstance(env_num, int) or env_num < 1:
            raise ValueError(
                f"env_num must be a positive integer, got {env_num!r} for env '{env_name}'"
            )
        group_id = str(uuid.uuid5(uuid.NAMESPACE_OID, f"{env_name}:{index}:{task_idx}"))
        for replica in range(env_num):
            target = replica_rounds[replica] if repeat_dataset_sequence else rows
            target.append({
                "job_id": job_id,
                "env_id": str(uuid.uuid4()),
                "env_name": env_name,
                "env_params": dict(env_params),
                "image": str(image),
                "group_id": group_id,
            })
    if repeat_dataset_sequence:
        # Replica-major across all blocks: one full pass over every dataset
        # block, then the next pass. Grouping per block instead would start all
        # replicas of a task together and defeat --stop-after-success-score.
        rows.extend(
            chain.from_iterable(
                replica_rounds[replica] for replica in sorted(replica_rounds)
            )
        )
    return rows
