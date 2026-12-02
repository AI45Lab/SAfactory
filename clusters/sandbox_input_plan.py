"""Ephemeral S3 download-plan delivery through ordinary execd services."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import shlex
import uuid
from contextvars import ContextVar
from pathlib import PurePosixPath
from typing import Any

PLAN_ROOT = PurePosixPath("/run/safactory-inputs")
MAX_PLAN_BYTES = 8 * 1024 * 1024
_private_upload: ContextVar[bool] = ContextVar("private_plan_upload", default=False)


class _PrivateUploadLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        # SDK 0.1.9 logs exceptions before returning them to our redaction layer.
        # Limit suppression to this task's sensitive upload, not other callers.
        return not _private_upload.get()


for _logger_name in (
    "opensandbox.adapters.filesystem_adapter",
    "opensandbox.adapters.converter.exception_converter",
):
    logging.getLogger(_logger_name).addFilter(_PrivateUploadLogFilter())


def _plan_directory(sandbox: Any, attempt_id: str) -> PurePosixPath:
    if getattr(sandbox, "_closed", False):
        raise RuntimeError("Download plans require an open execd connection")
    if not isinstance(attempt_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", attempt_id):
        raise ValueError("Invalid download-plan attempt ID")
    return PLAN_ROOT / attempt_id


async def _private_command(sandbox: Any, command: str) -> None:
    # Lazy import avoids the backend / configuration module dependency cycle.
    from .sandbox_cluster import run_sandbox_command

    try:
        result = await run_sandbox_command(sandbox, command, timeout_s=30.0)
    except asyncio.CancelledError:
        raise
    except Exception:
        raise RuntimeError("Private download-plan operation failed") from None
    if result.exit_code != 0:
        raise RuntimeError("Private download-plan operation failed")


async def write_private_plan(sandbox: Any, attempt_id: str, plan_bytes: bytes) -> str:
    """Upload through files API, verify digest and publish by atomic rename.

    The caller owns cancellation-safe cleanup through ``delete_private_plan``.
    A new attempt directory is required, so a retry cannot use stale input.
    The plan body is never included in a remote command or exception message.
    """
    directory = _plan_directory(sandbox, attempt_id)
    if not isinstance(plan_bytes, bytes) or not 0 < len(plan_bytes) <= MAX_PLAN_BYTES:
        raise ValueError("Download plan must contain between 1 byte and 8 MiB")
    try:
        content = plan_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("Download plan must be UTF-8") from None
    root, target = shlex.quote(str(PLAN_ROOT)), shlex.quote(str(directory))
    await _private_command(
        sandbox,
        f"umask 077; [ ! -L /run ] && [ ! -L {root} ] && "
        f"mkdir -p -- {root} && chmod 700 -- {root} && mkdir -m 700 -- {target}",
    )
    temporary = directory / f".plan-{uuid.uuid4().hex}.part"
    published = directory / "plan.json"
    upload_token = _private_upload.set(True)
    try:
        # SDK permissions use decimal notation (600), not the Python 0o600.
        upload = asyncio.create_task(sandbox.files.write_file(str(temporary), content, mode=600))
        cancellation = None
        while True:
            try:
                await asyncio.shield(upload)
                break
            except asyncio.CancelledError as error:
                cancellation = cancellation or error
                if upload.done():
                    raise cancellation
                # Let the bounded SDK request settle before caller cleanup.
                # Otherwise a late upload may recreate an already deleted plan.
            except Exception:
                if cancellation is not None:
                    raise cancellation
                raise
        if cancellation is not None:
            raise cancellation
    except asyncio.CancelledError:
        raise
    except Exception:
        # SDK errors can include a request body. Do not propagate their chain.
        raise RuntimeError("Private download-plan upload failed") from None
    finally:
        _private_upload.reset(upload_token)
    temporary_q, published_q = shlex.quote(str(temporary)), shlex.quote(str(published))
    digest = hashlib.sha256(plan_bytes).hexdigest()
    await _private_command(
        sandbox,
        f"[ ! -L {temporary_q} ] && [ -f {temporary_q} ] && "
        f"chmod 600 -- {temporary_q} && "
        f"[ \"$(sha256sum -- {temporary_q} | cut -d ' ' -f 1)\" = {digest} ] && "
        f"mv -T -- {temporary_q} {published_q}",
    )
    return str(published)


async def delete_private_plan(sandbox: Any, attempt_id: str) -> None:
    """Idempotently remove only the fixed private directory for this attempt."""
    directory = _plan_directory(sandbox, attempt_id)
    target, root = shlex.quote(str(directory)), shlex.quote(str(PLAN_ROOT))
    await _private_command(
        sandbox,
        f"[ ! -L /run ] && [ ! -L {root} ] && [ ! -L {target} ] && "
        f"rm -rf -- {target}",
    )
