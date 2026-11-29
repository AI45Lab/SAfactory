from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import math
import os
import re
import shlex
import time
from contextlib import closing
from contextvars import ContextVar
from pathlib import Path, PurePosixPath
from threading import Event
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from clusters.protected_execd import MAX_PLAN_BYTES, delete_private_plan, write_private_plan
from clusters.sandbox_cluster import run_sandbox_command, sandbox_results_setup_command

from .episode_common import (
    RESULT_FILENAME,
    RUNNER_DIAGNOSTIC_PREFIXES,
    normalize_result,
    parse_result_output,
    result_artifact_path,
    runner_inputs,
    safe_path_part,
    tail,
)
from .types import SimulationAgentLease, SimulationStartRequest, SimulationStartResult

log = logging.getLogger("manager.sandbox_episode_runner")

_INPUT_SCRIPT = "/opt/safactory-harbor/input_bundle.py"
_INPUT_PYTHON = "/opt/harbor-env/bin/python"
_MAX_INPUT_OBJECTS = 2048
_planning_inputs: ContextVar[bool] = ContextVar("planning_sandbox_inputs", default=False)

for _logger_name in (
    "botocore.auth", "botocore.endpoint", "botocore.hooks", "botocore.regions",
    "botocore.parsers", "botocore.httpsession", "urllib3.connectionpool",
):
    logging.getLogger(_logger_name).addFilter(lambda _record: not _planning_inputs.get())


class InputPreparationError(RuntimeError):
    """An input failure that may be reported without exposing the download plan."""

    def __init__(self, stage: str, code: str) -> None:
        self.stage = stage
        self.code = code
        super().__init__(f"{stage}: {code}")


class SandboxInputPreparer:
    """Authorize and stage one Harbor bundle in the already allocated Sandbox."""

    def __init__(self, config: dict[str, Any]) -> None:
        self._profiles = config.get("s3_profiles", {})
        self._timeout_s = config.get("prepare_timeout_s", 900.0)
        self._slots = asyncio.Semaphore(config.get("max_concurrent_preparations", 4))

    async def prepare(
        self, *, lease: SimulationAgentLease, request: SimulationStartRequest,
    ) -> dict[str, Any]:
        params = request.env_params
        source = params.get("bundle_source")
        if (
            lease.runtime != "sandbox" or request.agent_name != "harbor"
            or not isinstance(source, dict) or set(source) != {"type", "profile"}
            or source["type"] != "s3" or not isinstance(source["profile"], str)
            or params.get("image_load_mode") != "task"
            or params.get("shared_images_subdir", "shared-images") != "shared-images"
        ):
            raise InputPreparationError("request", "invalid_s3_bundle_source")
        profile = self._profiles.get(source["profile"])
        if profile is None:
            raise InputPreparationError("request", "unknown_s3_profile")
        sandbox = lease.runtime_handle
        if not getattr(sandbox, "protected_execd", False):
            raise InputPreparationError("request", "protected_execd_required")

        dataset = params.get("dataset")
        task_id = dataset.get("task_id") if isinstance(dataset, dict) else None
        profile_subdir = params.get("profile_subdir", "harbor-runtime-profile")
        if any(
            not isinstance(value, str) or not value or value != value.strip()
            or value.startswith((".", "-")) or value in {"bin", "shared-images", "images", "payload.tar", "image-lock.json"}
            or any(char in "/\\:" or ord(char) < 32 or ord(char) == 127 for char in value)
            for value in (task_id, profile_subdir)
        ):
            raise InputPreparationError("request", "invalid_task_or_profile")
        root_value = params.get("bundle_root")
        root = PurePosixPath(root_value) if isinstance(root_value, str) else PurePosixPath()
        if (not root.is_relative_to("/work") or root == PurePosixPath("/work")
                or ".." in root.parts or str(root) != root_value or "\0" in root_value):
            raise InputPreparationError("request", "invalid_local_bundle_root")

        attempt = uuid4().hex
        identity = {
            "session_id": request.session_id, "attempt_id": attempt, "task_id": task_id,
        }
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._timeout_s
        cancelled = Event()
        uploading = False
        failure: BaseException | None = None
        stage = "plan"
        try:
            async with asyncio.timeout_at(deadline), self._slots:
                plan = await asyncio.to_thread(
                    self._plan, profile, identity, profile_subdir,
                    time.monotonic() + max(0, deadline - loop.time()), cancelled,
                )
                stage = "transfer"
                uploading = True
                path = await write_private_plan(sandbox, attempt, plan)
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise TimeoutError
                stage = "download"
                command_args = [
                    _INPUT_PYTHON, "-I", _INPUT_SCRIPT,
                    "--plan", path, "--plan-sha256", hashlib.sha256(plan).hexdigest(),
                    "--session-id", request.session_id, "--attempt-id", attempt,
                    "--task-id", task_id, "--profile-subdir", profile_subdir,
                    "--bundle-root", str(root), "--timeout-s", str(remaining),
                ]
                if urlsplit(profile["endpoint_url"]).scheme == "http":
                    command_args.append("--allow-http")
                output = await run_sandbox_command(sandbox, shlex.join(command_args), timeout_s=remaining)
                if output.exit_code != 0:
                    detail = output.stderr.strip()
                    if detail == "input download deadline or authorization expired":
                        raise TimeoutError
                    code = {
                        "input object is missing": "object_missing",
                        "object download authorization denied": "s3_access_denied",
                        "input object snapshot changed": "object_changed",
                        "shared Harbor inputs are missing or invalid": "shared_inputs_invalid",
                        "shared Harbor inputs are unreadable": "shared_inputs_unreadable",
                        "locked shared image archive is missing or invalid": "shared_archive_invalid",
                    }.get(detail, "download_failed")
                    raise InputPreparationError(stage, code)
                if len(output.stdout) > 8192:
                    raise InputPreparationError(stage, "receipt_invalid")
                receipt = json.loads(output.stdout)
                if not isinstance(receipt, dict) or any(
                    receipt.get(key) != value for key, value in {**identity, "bundle_root": str(root)}.items()
                ):
                    raise InputPreparationError(stage, "receipt_mismatch")
                count, size = receipt.get("file_count"), receipt.get("bytes")
                elapsed, digest = receipt.get("elapsed_s"), receipt.get("lock_sha256")
                if (
                    type(count) is not int or not 1 <= count <= _MAX_INPUT_OBJECTS
                    or type(size) is not int or size < 0
                    or type(elapsed) not in (float, int) or not math.isfinite(elapsed) or elapsed < 0
                    or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                ):
                    raise InputPreparationError(stage, "receipt_invalid")
                return {
                    "attempt_id": attempt, "file_count": count, "bytes": size,
                    "elapsed_s": elapsed, "lock_sha256": digest,
                }
        except (InputPreparationError, TimeoutError, asyncio.CancelledError) as exc:
            failure = exc
            raise
        except Exception:
            failure = InputPreparationError(stage, f"{stage}_failed")
            raise failure from None
        finally:
            cancelled.set()
            if uploading:
                cleanup = asyncio.create_task(delete_private_plan(sandbox, attempt))
                cancellation = None
                while True:
                    try:
                        await asyncio.shield(cleanup)
                        break
                    except asyncio.CancelledError as exc:
                        cancellation = exc
                        if cleanup.done():
                            break
                    except Exception:
                        if failure is None and cancellation is None:
                            raise InputPreparationError("cleanup", "private_plan_cleanup_failed") from None
                        log.warning("Sandbox input plan cleanup failed: session=%s", request.session_id)
                        break
                if cancellation is not None:
                    raise cancellation

    @staticmethod
    def _plan(
        profile: dict[str, Any], identity: dict[str, str], profile_subdir: str,
        deadline: float, cancelled: Event,
    ) -> bytes:
        from boto3.session import Session
        from botocore.config import Config
        from botocore.exceptions import ClientError

        def check_budget() -> None:
            if cancelled.is_set() or time.monotonic() >= deadline:
                raise TimeoutError

        check_budget()
        creds = {
            "aws_access_key_id": os.getenv(profile["access_key_id_env"]),
            "aws_secret_access_key": os.getenv(profile["secret_access_key_env"]),
        }
        if profile.get("session_token_env"):
            creds["aws_session_token"] = os.getenv(profile["session_token_env"])
        if not all(creds.values()):
            raise InputPreparationError("plan", "missing_s3_credentials")

        bucket, endpoint = profile["bucket"], profile["endpoint_url"]
        task_id = identity["task_id"]
        prefix = f'{profile["prefix"]}/{task_id}/'
        payload_key, images_prefix = prefix + "payload.tar", prefix + "images/"
        token = _planning_inputs.set(True)
        try:
            with closing(Session(region_name=profile["region_name"], **creds).client(
                "s3", endpoint_url=endpoint,
                config=Config(
                    signature_version="s3v4", s3={"addressing_style": "path"}, proxies={},
                    connect_timeout=5, read_timeout=10,
                    retries={"mode": "standard", "total_max_attempts": 2},
                ),
            )) as s3:
                check_budget()
                payload = s3.head_object(Bucket=bucket, Key=payload_key)
                objects = [(payload_key, payload.get("ContentLength"), payload)]
                continuation: dict[str, str] = {}
                while True:
                    check_budget()
                    page = s3.list_objects_v2(Bucket=bucket, Prefix=images_prefix, **continuation)
                    for obj in page.get("Contents", []):
                        key = obj["Key"]
                        if key.startswith(images_prefix) and not key.endswith("/"):
                            objects.append((key, obj.get("Size"), obj))
                            if len(objects) > _MAX_INPUT_OBJECTS:
                                raise InputPreparationError("plan", "too_many_s3_objects")
                    if not page.get("IsTruncated"):
                        break
                    next_token = page.get("NextContinuationToken")
                    if not next_token or next_token == continuation.get("ContinuationToken"):
                        raise InputPreparationError("plan", "invalid_s3_page")
                    continuation = {"ContinuationToken": next_token}

                ttl = profile["url_ttl_s"]
                expires_at = time.time() + ttl
                files = []
                for key, size, info in objects:
                    check_budget()
                    relative = key[len(prefix):]
                    if (
                        any(part in {"", ".", ".."} for part in relative.split("/"))
                        or any(char in "\\\\:" or ord(char) < 32 or ord(char) == 127 for char in relative)
                        or type(size) is not int or size < 0
                    ):
                        raise InputPreparationError("plan", "invalid_s3_object")
                    version, etag = info.get("VersionId"), info.get("ETag")
                    params = {"Bucket": bucket, "Key": key}
                    headers = {}
                    if version and version != "null":
                        params["VersionId"] = version
                    elif isinstance(etag, str) and re.fullmatch(r'"[^"\\\x00-\x20\x7f]+"', etag):
                        params["IfMatch"] = etag
                        headers["If-Match"] = etag
                    else:
                        raise InputPreparationError("plan", "missing_s3_object_identity")
                    files.append({
                        "key": key, "relative_path": f"{task_id}/{relative}", "size": size,
                        "etag": etag, "version_id": version, "headers": headers,
                        "url": s3.generate_presigned_url(
                            "get_object", Params=params, ExpiresIn=ttl, HttpMethod="GET",
                        ),
                    })
                body = json.dumps({
                    **identity, "schema": 2, "profile_subdir": profile_subdir,
                    "endpoint_url": endpoint, "expires_at": expires_at, "files": files,
                }, separators=(",", ":")).encode("utf-8")
                if len(body) > MAX_PLAN_BYTES:
                    raise InputPreparationError("plan", "s3_plan_too_large")
                return body
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code in {"404", "NotFound", "NoSuchKey"}:
                raise InputPreparationError("plan", "object_missing") from None
            if code in {"403", "AccessDenied"}:
                raise InputPreparationError("plan", "s3_access_denied") from None
            raise InputPreparationError("plan", "s3_request_failed") from None
        finally:
            _planning_inputs.reset(token)


class SandboxEpisodeRunner:
    """Runs one episode in an allocated OpenSandbox instance."""

    def __init__(self, *, timeout_s: float, input_preparer: SandboxInputPreparer | None = None) -> None:
        self.timeout_s = float(timeout_s)
        self._input_preparer = input_preparer

    async def start(
        self,
        lease: SimulationAgentLease,
        request: SimulationStartRequest,
    ) -> SimulationStartResult:
        preparation = None
        if request.env_params.get("bundle_source") is not None:
            try:
                if self._input_preparer is None:
                    raise InputPreparationError("request", "s3_input_storage_not_configured")
                preparation = await self._input_preparer.prepare(lease=lease, request=request)
            except (InputPreparationError, TimeoutError) as exc:
                timed_out = isinstance(exc, TimeoutError)
                return SimulationStartResult(
                    session_id=request.session_id, status="failed", total_reward=None,
                    step_count=0, terminated=True, truncated=False,
                    error_text="Sandbox input preparation timed out" if timed_out else str(exc),
                    metrics={
                        "phase": "input_prepare", "sandbox_id": lease.resource_id,
                        "timeout_layer": "sandbox_input" if timed_out else "",
                    },
                )
        result = await self._start_runner(lease, request)
        if preparation is not None:
            result.metrics["input_preparation"] = preparation
        return result

    async def _start_runner(
        self,
        lease: SimulationAgentLease,
        request: SimulationStartRequest,
    ) -> SimulationStartResult:
        sandbox = lease.runtime_handle
        if sandbox is None:
            raise RuntimeError(f"Sandbox lease missing runtime handle: {lease.agent_name}/{lease.agent_id}")
        if not lease.run_command:
            raise RuntimeError(f"Sandbox lease missing run_command: {lease.agent_name}/{lease.agent_id}")
        artifact_required = lease.agent_name == "harbor" or (
            str(lease.env_params.get("reward_source") or "").strip().lower() == "runner"
        )
        if artifact_required and lease.result_mode == "exit_code":
            raise ValueError("Harbor and runner rewards require a JSON result artifact")

        cfg = dict(lease.runtime_config or {})
        gateway_base_url = str(cfg.get("gateway_base_url") or request.gateway_base_url).rstrip("/")
        _, payload, runner_env = runner_inputs(
            request, gateway_base_url=gateway_base_url, containerize_local_gateway=False,
        )
        env = {**dict(cfg.get("env", {}) or {}), **runner_env}
        artifact_path = result_artifact_path(request).replace(
            "/app/results/", "/sandbox-data/results/", 1,
        )
        env["SAFACTORY_RESULT_PATH"] = artifact_path
        encoded_payload = base64.b64encode(payload.encode("utf-8")).decode("ascii")
        command = f"printf %s {shlex.quote(encoded_payload)} | base64 -d | env "
        command += " ".join(shlex.quote(f"{key}={value}") for key, value in env.items())
        shell_command = lease.run_command
        if lease.workdir:
            shell_command = f"cd {shlex.quote(lease.workdir)} && {shell_command}"
        command += f" sh -lc {shlex.quote(shell_command)}"
        if artifact_required:
            # Retries share the session's result path. Require this attempt to
            # produce its own result instead of accepting an earlier reward.
            command = f"rm -f -- {shlex.quote(artifact_path)} && {command}"

        session_dir = PurePosixPath(artifact_path).parent
        target = shlex.quote(str(session_dir))
        # Check ancestors again at cleanup: a runner may have replaced a path.
        directories = " && ".join(
            f"[ ! -L {shlex.quote(str(path))} ]"
            for path in (*reversed(session_dir.parents), session_dir)
        )
        cleanup_command = (
            f"if [ -e {target} ] || [ -L {target} ]; then "
            f"{directories} && [ -d {target} ] && "
            f"find -P {target} -type d -exec chmod -- a+rwX {{}} \\; "
            "-o -type f -exec chmod -- a+rwX {} +; fi"
        )
        # The trap covers ordinary runner exits; the management-side finally
        # also runs after SDK errors, interrupts and external cancellation.
        exit_trap = (
            'status=$?; trap - EXIT; '
            f"{cleanup_command}; exit \"$status\""
        )
        command = (
            f"{sandbox_results_setup_command(str(session_dir.parent))} && "
            f"{sandbox_results_setup_command(str(session_dir))} && "
            f"{{ trap {shlex.quote(exit_trap)} EXIT; {command}; }}"
        )

        timeout_s = min(self.timeout_s, float(cfg.get("command_timeout_s") or self.timeout_s))
        execution = asyncio.create_task(run_sandbox_command(sandbox, command, timeout_s=timeout_s))
        cancellation = None
        try:
            while True:
                try:
                    output = await asyncio.shield(execution)
                    break
                except asyncio.CancelledError as exc:
                    if cancellation is None:
                        cancellation = exc
                        execution.cancel()
                    # Repeated cancellation must not interrupt the SDK's remote
                    # interrupt request or let cleanup overlap the main command.
                    if execution.done():
                        raise cancellation
                except asyncio.TimeoutError:
                    if cancellation is not None:
                        raise cancellation
                    return SimulationStartResult(
                        session_id=request.session_id,
                        status="truncated",
                        total_reward=None,
                        step_count=0,
                        terminated=True,
                        truncated=True,
                        error_text=f"sandbox command timed out after {timeout_s:.1f}s",
                        metrics={
                            "timeout_layer": "sandbox_command",
                            "outer_timeout_s": timeout_s,
                            "inner_timeout_s": float(request.agent_start_timeout_s),
                            "sandbox_id": lease.resource_id,
                        },
                    )
                except Exception:
                    if cancellation is not None:
                        raise cancellation
                    raise
        finally:
            cleanup = asyncio.create_task(run_sandbox_command(sandbox, cleanup_command, timeout_s=30.0))
            while True:
                try:
                    permissions = await asyncio.shield(cleanup)
                    if permissions.exit_code != 0 or permissions.stderr:
                        log.warning(
                            "Sandbox results permission cleanup failed: resource=%s path=%s exit_code=%s stderr=%s",
                            lease.resource_id, session_dir, permissions.exit_code, tail(permissions.stderr),
                        )
                    break
                except asyncio.CancelledError as exc:
                    cancellation = cancellation or exc
                    if cleanup.done():
                        log.warning("Sandbox results permission cleanup cancelled: resource=%s path=%s", lease.resource_id, session_dir)
                        break
                except Exception:
                    log.warning(
                        "Sandbox results permission cleanup failed: resource=%s path=%s",
                        lease.resource_id, session_dir, exc_info=True,
                    )
                    break
            if cancellation is not None:
                raise cancellation

        for raw_line in output.stderr.splitlines():
            line = raw_line.strip()
            if any(line.startswith(prefix) for prefix in RUNNER_DIAGNOSTIC_PREFIXES):
                log.debug("Sandbox runner diagnostic: resource=%s payload=%s", lease.resource_id, line)

        if output.exit_code != 0:
            raise RuntimeError(
                f"Sandbox runner failed: resource={lease.resource_id} exit_code={output.exit_code} "
                f"stdout={tail(output.stdout)} stderr={tail(output.stderr)}"
            )
        if lease.result_mode == "exit_code":
            return SimulationStartResult(
                session_id=request.session_id,
                status="succeeded",
                total_reward=None,
                step_count=0,
                terminated=True,
                truncated=False,
                metrics={
                    "result_mode": "exit_code",
                    "sandbox_id": lease.resource_id,
                    "stdout_tail": tail(output.stdout),
                    "stderr_tail": tail(output.stderr),
                },
            )

        if artifact_required:
            # Native rewards come from the persisted runner result, even when
            # stdout contains another parseable result.
            body = await self._read_result_artifact(
                sandbox, artifact_path, timeout_s, request, require_native_result=True,
            )
            source = "artifact"
        else:
            try:
                body = parse_result_output(output.stdout)
                source = "stdout"
            except Exception:
                body = await self._read_result_artifact(sandbox, artifact_path, timeout_s, request)
                source = "artifact"

        result = normalize_result(body, session_id=request.session_id)
        result.metrics = dict(result.metrics or {})
        result.metrics.update(
            {
                "runtime": "sandbox",
                "sandbox_id": lease.resource_id,
                "result_source": source,
                "result_artifact_path": artifact_path,
            }
        )
        return result

    @staticmethod
    async def _read_result_artifact(
        sandbox: Any, artifact_path: str, timeout_s: float,
        request: SimulationStartRequest, *, require_native_result: bool = False,
    ) -> dict[str, Any]:
        artifact = await run_sandbox_command(
            sandbox, f"cat -- {shlex.quote(artifact_path)}", timeout_s=min(30.0, timeout_s),
        )
        if artifact.exit_code != 0:
            raise RuntimeError(
                f"Sandbox runner result artifact could not be read: {artifact_path}; "
                f"{tail(artifact.stderr or artifact.stdout)}"
            )
        try:
            body = json.loads(artifact.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Sandbox runner result artifact contains invalid JSON: {artifact_path}") from exc
        if not isinstance(body, dict):
            raise RuntimeError("Sandbox runner result artifact must contain a JSON object")
        if require_native_result:
            if body.get("session_id") != request.session_id:
                raise RuntimeError("Sandbox result artifact session_id does not match the current session")
            if not body.get("status"):
                raise RuntimeError("Sandbox result artifact is missing its rollout status")
            if isinstance(body.get("total_reward"), bool):
                raise RuntimeError("Sandbox result artifact total_reward must be numeric, not boolean")
        local_path = (
            Path.cwd() / "results"
            / safe_path_part(request.job_id)
            / safe_path_part(request.session_id)
            / RESULT_FILENAME
        )
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_text(artifact.stdout, encoding="utf-8")
        return body

    async def close(self) -> None:
        return
