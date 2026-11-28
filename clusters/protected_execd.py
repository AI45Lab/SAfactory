"""Authenticated execd transport and ephemeral, private download-plan delivery.

The HTTPS gateway and its authorization / no-bypass network policy must be
deployed separately. This module does not make the platform's public proxy
authenticated merely by adding a header.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import shlex
import ssl
import uuid
from contextvars import ContextVar
from pathlib import Path, PurePosixPath
from typing import Any, Mapping
from urllib.parse import urlsplit

import httpx

PLAN_ROOT = PurePosixPath("/run/safactory-inputs")
MAX_PLAN_BYTES = 8 * 1024 * 1024
_CONFIG_KEYS = {"base_url", "ca_file", "client_cert_file", "client_key_file"}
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


def normalize_protected_execd(value: Any) -> dict[str, str]:
    """Validate an optional, explicit mTLS gateway configuration."""
    if value is None or value == {}:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError("sandbox.protected_execd must be a mapping")
    if set(value) != _CONFIG_KEYS:
        raise ValueError(
            "sandbox.protected_execd requires exactly base_url, ca_file, "
            "client_cert_file and client_key_file"
        )
    base_url = value["base_url"]
    if not isinstance(base_url, str) or any(char.isspace() or ord(char) < 32 for char in base_url):
        raise ValueError("sandbox.protected_execd.base_url must be an HTTPS URL")
    try:
        parsed = urlsplit(base_url)
        valid = (
            parsed.scheme == "https" and parsed.hostname and parsed.port != 0
            and not parsed.username and not parsed.password
            and not parsed.query and not parsed.fragment
            and "\\" not in base_url
            and re.fullmatch(r"(?:/[A-Za-z0-9._~-]+)*/?", parsed.path) is not None
            and all(part not in {".", ".."} for part in parsed.path.split("/"))
        )
    except ValueError:
        valid = False
    if not valid:
        raise ValueError("sandbox.protected_execd.base_url must be HTTPS without credentials, query or fragment")
    normalized = {"base_url": base_url.rstrip("/")}
    for key in ("ca_file", "client_cert_file", "client_key_file"):
        raw = value[key]
        if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
            raise ValueError(f"sandbox.protected_execd.{key} must name a certificate file")
        path = Path(raw).expanduser()
        if not path.is_absolute() or not path.is_file():
            raise ValueError(f"sandbox.protected_execd.{key} must be an existing absolute file")
        normalized[key] = str(path)
    return normalized


def create_protected_execd_transport(config: Mapping[str, str]) -> httpx.AsyncHTTPTransport:
    """Create a verified mTLS transport; never inherit an environment proxy."""
    try:
        context = ssl.create_default_context(cafile=config["ca_file"])
        context.load_cert_chain(config["client_cert_file"], config["client_key_file"])
        return httpx.AsyncHTTPTransport(verify=context, trust_env=False)
    except Exception:
        # Do not expose private-key parser details or content through errors.
        raise ValueError("Unable to initialize protected execd mTLS credentials") from None


def protected_execd_url(config: Mapping[str, str], sandbox_id: str, port: int) -> str:
    if not isinstance(sandbox_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,255}", sandbox_id):
        raise ValueError("Invalid Sandbox ID for protected execd")
    if not 1 <= port <= 65535:
        raise ValueError("Invalid protected execd port")
    return f"{config['base_url']}/v1/sandboxes/{sandbox_id}/proxy/{port}"


def _plan_directory(sandbox: Any, attempt_id: str) -> PurePosixPath:
    if not getattr(sandbox, "protected_execd", False) or getattr(sandbox, "_closed", False):
        raise RuntimeError("Private plans require an open, authenticated execd connection")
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
