from __future__ import annotations

import asyncio
import base64
import json
import logging
import shlex
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit

from clusters.sandbox_cluster import run_sandbox_command, sandbox_results_setup_command
from env.harbor.s3.input_storage import (
    InputPreparationError,
    S3BundlePreparer,
    SandboxFilesTransport,
    download_failure_code,
    input_bundle_argv,
    parse_receipt,
)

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


class SandboxInputPreparer:
    """Authorize and stage one Harbor bundle in the already allocated Sandbox."""

    def __init__(self, config: dict[str, Any]) -> None:
        self._slots = asyncio.Semaphore(int((config or {}).get("max_concurrent_preparations", 4)))
        self._preparer = S3BundlePreparer(
            config, runtime="sandbox", slots=self._slots, acquire_slot=False,
        )

    async def prepare(
        self, *, lease: SimulationAgentLease, request: SimulationStartRequest,
    ) -> dict[str, Any]:
        async with self._slots:
            return await self._prepare_locked(lease=lease, request=request)

    async def _prepare_locked(
        self, *, lease: SimulationAgentLease, request: SimulationStartRequest,
    ) -> dict[str, Any]:
        sandbox = lease.runtime_handle
        transport = SandboxFilesTransport(sandbox)
        prepared = None
        failure: BaseException | None = None
        stage = "download"
        try:
            prepared = await self._preparer.prepare(
                lease=lease, request=request, transport=transport,
            )
            bundle = prepared.bundle_request
            profile = prepared.profile
            download_timeout = min(prepared.remaining_s, self._preparer.download_timeout_s)
            command_args = input_bundle_argv(
                prepared.plan_path, prepared.plan_sha256, prepared.identity,
                bundle.bundle_root, download_timeout,
                profile_subdir=bundle.profile_subdir,
                allow_http=urlsplit(profile.endpoint_url).scheme == "http",
            )
            output = await run_sandbox_command(sandbox, shlex.join(command_args), timeout_s=download_timeout)
            if output.exit_code != 0:
                code = download_failure_code(output.stderr)
                if code == "timeout":
                    raise TimeoutError
                raise InputPreparationError(stage, code)
            return parse_receipt(
                output.stdout,
                identity={**prepared.identity, "bundle_root": bundle.bundle_root},
                expected_count=prepared.expected_count,
                expected_bytes=prepared.expected_bytes,
            )
        except (InputPreparationError, TimeoutError, asyncio.CancelledError) as exc:
            failure = exc
            raise
        except Exception:
            failure = InputPreparationError(stage, "download_failed")
            raise failure from None
        finally:
            if prepared is not None:
                cleanup = asyncio.create_task(transport.discard(prepared.attempt_id))
                cancellation = None
                while True:
                    try:
                        await asyncio.shield(cleanup)
                        break
                    except asyncio.CancelledError as exc:
                        cancellation = cancellation or exc
                        if cleanup.done():
                            break
                    except Exception:
                        if failure is None and cancellation is None:
                            raise InputPreparationError("cleanup", "private_plan_cleanup_failed") from None
                        log.warning("Sandbox input plan cleanup failed: session=%s", request.session_id)
                        break
                if cancellation is not None:
                    raise cancellation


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
                metrics = {
                    "phase": "input_prepare", "sandbox_id": lease.resource_id,
                    "timeout_layer": "sandbox_input" if timed_out else "",
                }
                if not timed_out and isinstance(exc, InputPreparationError):
                    metrics["input_prepare_stage"] = exc.stage
                    metrics["input_prepare_code"] = exc.code
                return SimulationStartResult(
                    session_id=request.session_id, status="failed", total_reward=None,
                    step_count=0, terminated=True, truncated=False,
                    error_text="Sandbox input preparation timed out" if timed_out else str(exc),
                    metrics=metrics,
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
