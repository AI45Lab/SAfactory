from __future__ import annotations

import asyncio
import json
import logging
import shlex
import time
from pathlib import Path, PurePosixPath
from typing import Any, Dict
from urllib.parse import urlsplit

from clusters.rjob_cluster import (
    RJOB_FAILED_STATUSES,
    RJOB_SUCCEEDED_STATUSES,
    RJobClusterBackend,
    merge_env_dicts as _merge_dicts,
)
from core.perf_trace import PerfTrace
from s3.input_storage import (
    InputPreparationError,
    PreparedPlan,
    ResultsDirTransport,
    S3BundlePreparer,
    download_failure_code,
    input_bundle_argv,
    parse_receipt,
)

from .episode_common import (
    json_for_log,
    normalize_result,
    parse_result_artifact,
    parse_result_output,
    result_artifact_candidates,
    result_artifact_path,
    runner_inputs,
    safe_path_part,
    tail,
)
from .types import SimulationAgentLease, SimulationStartRequest, SimulationStartResult

log = logging.getLogger("manager.rjob_episode_runner")

_CONTAINER_RESULTS_ROOT = "/app/results"
_MAX_ERROR_LOG_BYTES = 65536


class RJobInputPreparer:
    """Prepare one S3 input plan and publish it to the episode results directory."""

    def __init__(
        self,
        config: dict[str, Any],
        *,
        results_root: Path | str | None = None,
        container_results_root: str = _CONTAINER_RESULTS_ROOT,
    ) -> None:
        self._preparer = S3BundlePreparer(config, runtime="rjob")
        self._results_root = Path(results_root) if results_root is not None else Path.cwd() / "results"
        self._container_results_root = PurePosixPath(container_results_root)

    @property
    def download_timeout_s(self) -> float:
        return self._preparer.download_timeout_s

    async def prepare(
        self, *, lease: SimulationAgentLease, request: SimulationStartRequest,
    ) -> tuple[PreparedPlan, ResultsDirTransport]:
        relative = PurePosixPath(safe_path_part(request.job_id)) / safe_path_part(request.session_id)
        transport = ResultsDirTransport(
            local_dir=self._results_root / relative,
            container_dir=self._container_results_root / relative,
        )
        max_bytes = None
        cfg = dict(lease.runtime_config or {})
        limit_mb = cfg.get("local_storage_in_mb")
        if limit_mb is not None:
            max_bytes = int(float(limit_mb) * 1024 * 1024)
        prepared = await self._preparer.prepare(
            lease=lease, request=request, transport=transport, max_bytes=max_bytes,
        )
        return prepared, transport

    def build_prelude(self, prepared: PreparedPlan, transport: ResultsDirTransport) -> str:
        return build_rjob_input_prelude(
            prepared=prepared, transport=transport, download_timeout_s=self.download_timeout_s,
        )


def build_rjob_input_prelude(
    *, prepared: PreparedPlan, transport: ResultsDirTransport, download_timeout_s: float,
) -> str:
    bundle = prepared.bundle_request
    profile = prepared.profile
    argv = input_bundle_argv(
        prepared.plan_path, prepared.plan_sha256, prepared.identity,
        bundle.bundle_root, download_timeout_s,
        profile_subdir=bundle.profile_subdir,
        allow_http=urlsplit(profile.endpoint_url).scheme == "http",
    )
    quote = shlex.quote
    bundle_root = quote(bundle.bundle_root)
    receipt = quote(transport.container_receipt_path)
    error_log = quote(transport.container_error_log_path)
    bundle_root_error = "bundle destination must be an existing absolute directory without symbolic links"
    return "\n".join([
        "set -eu",
        f"if [ ! -e {bundle_root} ] && [ ! -L {bundle_root} ]; then",
        f"  mkdir -p -- {bundle_root} || {{ printf '%s\\n' {quote(bundle_root_error)} > {error_log}; exit 1; }}",
        "fi",
        f"if [ -L {bundle_root} ] || [ ! -d {bundle_root} ] || [ ! -w {bundle_root} ]; then",
        f"  printf '%s\\n' {quote(bundle_root_error)} > {error_log}",
        "  exit 1",
        "fi",
        f"if {shlex.join(argv)} > {receipt} 2> {error_log}; then :; else",
        f"  rm -f -- {receipt}",
        "  exit 1",
        "fi",
    ])


def _read_limited(path: Path, limit: int) -> str:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            return stream.read(limit + 1)
    except OSError:
        return ""


class RJobEpisodeRunner:
    """Runs one episode as one RJob job."""

    def __init__(
        self, *, timeout_s: float, input_preparer: RJobInputPreparer | None = None,
    ) -> None:
        self.timeout_s = float(timeout_s)
        self._cluster = RJobClusterBackend()
        self._input_preparer = input_preparer

    async def start(
        self,
        lease: SimulationAgentLease,
        request: SimulationStartRequest,
    ) -> SimulationStartResult:
        cfg = dict(lease.runtime_config or {})
        poll_interval_s = float(cfg.get("poll_interval_s", 5.0) or 5.0)
        timeout_s = float(request.agent_start_timeout_s or self.timeout_s)
        starting_timeout_s = float(cfg.get("starting_timeout_s") or 0) or None
        running_timeout_s = float(cfg.get("running_timeout_s") or 0) or None
        trace = PerfTrace(
            "rjob_episode.start",
            logger=log,
            context={
                "job_id": request.job_id,
                "session_id": request.session_id,
                "group_id": request.group_id,
                "agent_name": lease.agent_name,
                "agent_id": lease.agent_id,
                "row_id": lease.row_id,
                "runtime": lease.runtime,
                "result_mode": lease.result_mode,
                "image": lease.image,
                "resource_name": lease.resource_name,
                "timeout_s": timeout_s,
                "poll_interval_s": poll_interval_s,
            },
        )

        submitted_name = ""
        terminal_status = "Unknown"
        logs_text = ""
        logs_error = ""
        result: SimulationStartResult | None = None
        timings_ms: Dict[str, float] = {}
        status_poll_count = 0
        summary_status = "failed"
        summary_extra: Dict[str, Any] = {}
        prepared: PreparedPlan | None = None
        input_transport: ResultsDirTransport | None = None
        input_metrics: dict[str, Any] | None = None
        episode_started = time.perf_counter()
        try:
            if not lease.image:
                raise RuntimeError(f"RJob lease missing image: {lease.agent_name}/{lease.agent_id}")
            if not lease.run_command:
                raise RuntimeError(f"RJob lease missing run_command: {lease.agent_name}/{lease.agent_id}")

            if request.env_params.get("bundle_source") is not None:
                try:
                    if self._input_preparer is None:
                        raise InputPreparationError("request", "s3_input_storage_not_configured")
                    prepared, input_transport = await self._input_preparer.prepare(
                        lease=lease, request=request,
                    )
                except (InputPreparationError, TimeoutError) as exc:
                    timed_out = isinstance(exc, TimeoutError)
                    metrics: Dict[str, Any] = {
                        "runtime": "rjob",
                        "phase": "input_prepare",
                        "timeout_layer": "rjob_input" if timed_out else "",
                    }
                    if not timed_out and isinstance(exc, InputPreparationError):
                        metrics["input_prepare_stage"] = exc.stage
                        metrics["input_prepare_code"] = exc.code
                    result = SimulationStartResult(
                        session_id=request.session_id,
                        status="failed",
                        total_reward=None,
                        step_count=0,
                        terminated=True,
                        truncated=False,
                        error_text=(
                            "RJob input preparation timed out" if timed_out else str(exc)
                        ),
                        metrics=metrics,
                    )
                    summary_status = result.status
                    summary_extra = {
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "phase": "input_prepare",
                    }
                    return result

            with trace.span("resolve_gateway_base_url"):
                gateway_base_url = self._cluster.resolve_gateway_base_url(cfg, request)
            with trace.span("build_request_payload"):
                request_params, _, runner_env = runner_inputs(
                    request, gateway_base_url=gateway_base_url, containerize_local_gateway=False,
                )
            with trace.span("client_init"):
                client = self._cluster.client(cfg)

            rjob_name = self._cluster.build_job_name(cfg, lease, request)
            trace.update_context(requested_rjob_name=rjob_name)
            command_prefix = None
            if prepared is not None and input_transport is not None and self._input_preparer is not None:
                command_prefix = self._input_preparer.build_prelude(prepared, input_transport)
            with trace.span("build_job", requested_rjob_name=rjob_name):
                merged_env = _merge_dicts(cfg.get("env"), runner_env)
                job = self._cluster.build_job(
                    cfg=cfg,
                    lease=lease,
                    request=request,
                    rjob_name=rjob_name,
                    env=merged_env,
                    command_prefix=command_prefix,
                )
                submit_kwargs = self._cluster.submit_kwargs(cfg)
            trace.update_context(
                dry_run=bool(submit_kwargs.get("dry_run")),
                predict_only=bool(submit_kwargs.get("predict_only")),
            )

            log.debug(
                "RJob submit params: env=%s agent_id=%s rjob=%s params=%s",
                lease.agent_name,
                lease.agent_id,
                rjob_name,
                self._safe_json_for_log(
                    {
                        "request": request_params,
                        "image": lease.image,
                        "workdir": lease.workdir,
                        "run_command": lease.run_command,
                        "result_artifact_path": result_artifact_path(request),
                        "submit": submit_kwargs,
                        "resources": cfg.get("resources") or cfg.get("default_resources") or {},
                        "mount_config": cfg.get("mount_config") or [],
                    }
                ),
            )

            started = time.perf_counter()
            with trace.span("submit_job", requested_rjob_name=rjob_name):
                submitted = await self._cluster.submit_job(client, job, submit_kwargs)
            timings_ms["rjob_submit_ms"] = _elapsed_ms(started)
            trace.update_context(rjob_submit_ms=timings_ms["rjob_submit_ms"])
            submitted_name = str(submitted or rjob_name).strip()
            trace.update_context(submitted_rjob_name=submitted_name)
            trace.mark(
                "job_submitted",
                submitted_rjob_name=submitted_name,
                rjob_submit_ms=timings_ms["rjob_submit_ms"],
            )
            if not submitted_name and (submit_kwargs.get("dry_run") or submit_kwargs.get("predict_only")):
                result = SimulationStartResult(
                    session_id=request.session_id,
                    status="succeeded",
                    total_reward=None,
                    step_count=0,
                    terminated=True,
                    truncated=False,
                    metrics={"runtime": "rjob", "dry_run": bool(submit_kwargs.get("dry_run"))},
                )
                summary_status = result.status
                return result
            if not submitted_name:
                raise RuntimeError("RJobClient.submit returned empty job name")

            started = time.perf_counter()
            with trace.span("wait_terminal", submitted_rjob_name=submitted_name):
                terminal_status, status_poll_count = await self._cluster.wait_terminal(
                    client,
                    submitted_name,
                    timeout_s=timeout_s,
                    poll_interval_s=poll_interval_s,
                    starting_timeout_s=starting_timeout_s,
                    running_timeout_s=running_timeout_s,
                    trace=trace,
                )
            timings_ms["rjob_wait_terminal_ms"] = _elapsed_ms(started)
            trace.update_context(rjob_status=terminal_status, status_poll_count=status_poll_count)
            try:
                started = time.perf_counter()
                with trace.span("fetch_logs", submitted_rjob_name=submitted_name, terminal_status=terminal_status):
                    logs_text = await self._cluster.logs_text(client, submitted_name)
                timings_ms["rjob_fetch_logs_ms"] = _elapsed_ms(started)
                trace.mark("logs_fetched", log_chars=len(logs_text))
            except Exception as exc:
                logs_error = str(exc)
                timings_ms["rjob_fetch_logs_ms"] = _elapsed_ms(started)
                trace.mark("logs_fetch_failed", error=logs_error, error_type=type(exc).__name__)

            if prepared is not None and input_transport is not None:
                input_metrics, input_error = self._collect_input_receipt(input_transport, prepared)
                if input_error is not None:
                    result = self._input_failure_result(
                        request=request,
                        error=input_error,
                        job_name=submitted_name,
                        terminal_status=terminal_status,
                        logs_text=logs_text,
                    )
                    summary_status = result.status
                    summary_extra = {
                        "error_type": type(input_error).__name__,
                        "error": str(input_error),
                        "phase": "input_prepare",
                    }
                    return result

            started = time.perf_counter()
            with trace.span("parse_result", submitted_rjob_name=submitted_name, terminal_status=terminal_status):
                result = self._result_from_terminal_status(
                    terminal_status=terminal_status,
                    logs_text=logs_text,
                    lease=lease,
                    request=request,
                    job_name=submitted_name,
                )
            if logs_error:
                result.metrics = dict(result.metrics or {})
                result.metrics["logs_error"] = logs_error
            if input_metrics is not None:
                result.metrics = dict(result.metrics or {})
                result.metrics["input_preparation"] = input_metrics
            timings_ms["rjob_parse_result_ms"] = _elapsed_ms(started)
            summary_status = result.status
            return result
        except asyncio.CancelledError:
            summary_status = "cancelled"
            summary_extra = {"error_type": "CancelledError"}
            trace.update_context(error_type="CancelledError")
            raise
        except TimeoutError as exc:
            terminal_status = str(getattr(exc, "last_status", terminal_status) or terminal_status)
            status_poll_count = int(getattr(exc, "poll_count", status_poll_count) or status_poll_count)
            if submitted_name:
                started = time.perf_counter()
                with trace.span("stop_timed_out_job", submitted_rjob_name=submitted_name):
                    await self._cluster.stop_job(client, submitted_name)
                timings_ms["rjob_stop_ms"] = _elapsed_ms(started)
                started = time.perf_counter()
                with trace.span("fetch_timeout_logs", submitted_rjob_name=submitted_name):
                    logs_text = await self._cluster.logs_text(client, submitted_name, suppress_errors=True)
                timings_ms["rjob_fetch_timeout_logs_ms"] = _elapsed_ms(started)
            if prepared is not None and input_transport is not None:
                timeout_metrics, _ = self._collect_input_receipt(input_transport, prepared)
                if timeout_metrics is not None:
                    input_metrics = timeout_metrics
            timeout_metrics_dict = {
                "runtime": "rjob",
                "rjob_name": submitted_name or rjob_name,
                "rjob_status": terminal_status,
                "timeout_layer": "rjob_wait_terminal",
                "logs_tail": tail(logs_text),
            }
            if input_metrics is not None:
                timeout_metrics_dict["input_preparation"] = input_metrics
            result = SimulationStartResult(
                session_id=request.session_id,
                status="truncated",
                total_reward=None,
                step_count=0,
                terminated=True,
                truncated=True,
                error_text=str(exc),
                metrics=timeout_metrics_dict,
            )
            summary_status = result.status
            summary_extra = {
                "error_type": type(exc).__name__,
                "error": str(exc),
                "timeout_layer": "rjob_wait_terminal",
            }
            return result
        except Exception as exc:
            summary_status = "failed"
            summary_extra = {"error_type": type(exc).__name__, "error": str(exc)}
            trace.update_context(error_type=type(exc).__name__, error=str(exc))
            raise
        finally:
            try:
                if submitted_name:
                    cleanup_started = time.perf_counter()
                    with trace.span(
                        "cleanup_job",
                        submitted_rjob_name=submitted_name,
                        terminal_status=terminal_status,
                        cleanup_on_finish=bool(cfg.get("cleanup_on_finish", True)),
                        keep_failed_jobs=bool(cfg.get("keep_failed_jobs", False)),
                    ):
                        await self._cluster.cleanup_job(
                            client,
                            submitted_name,
                            cfg=cfg,
                            terminal_status=terminal_status,
                        )
                    timings_ms["rjob_cleanup_ms"] = _elapsed_ms(cleanup_started)
                timings_ms["rjob_total_ms"] = _elapsed_ms(episode_started)
                trace.update_context(**timings_ms)
                if result is not None:
                    self._attach_timing_metrics(
                        result,
                        trace=trace,
                        timings_ms=timings_ms,
                        submitted_name=submitted_name,
                        terminal_status=terminal_status,
                        status_poll_count=status_poll_count,
                    )
                    trace.update_context(
                        result_status=result.status,
                        result_reward=result.total_reward,
                        result_step_count=result.step_count,
                        result_truncated=result.truncated,
                    )
                trace.emit_summary(
                    status=summary_status,
                    submitted_rjob_name=submitted_name or None,
                    terminal_status=terminal_status,
                    status_poll_count=status_poll_count or None,
                    **summary_extra,
                )
            finally:
                if prepared is not None and input_transport is not None:
                    await self._discard_input_plan(input_transport, prepared, request)

    @staticmethod
    async def _discard_input_plan(
        transport: ResultsDirTransport, prepared: PreparedPlan, request: SimulationStartRequest,
    ) -> None:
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
                log.warning(
                    "RJob input plan cleanup failed: session=%s attempt=%s",
                    request.session_id, prepared.attempt_id,
                )
                break
        if cancellation is not None:
            raise cancellation

    async def close(self) -> None:
        return

    @staticmethod
    def _collect_input_receipt(
        transport: ResultsDirTransport, prepared: PreparedPlan,
    ) -> tuple[dict[str, Any] | None, InputPreparationError | None]:
        raw_receipt = _read_limited(transport.local_receipt_path, 8192)
        if raw_receipt.strip():
            try:
                metrics = parse_receipt(
                    raw_receipt,
                    identity={**prepared.identity, "bundle_root": prepared.bundle_request.bundle_root},
                    expected_count=prepared.expected_count,
                    expected_bytes=prepared.expected_bytes,
                    stage="receipt",
                )
                return metrics, None
            except InputPreparationError as exc:
                return None, exc
        error_log = _read_limited(transport.local_error_log_path, _MAX_ERROR_LOG_BYTES)
        detail = error_log.strip()
        code = download_failure_code(detail) if detail else "input_preparation_failed"
        return None, InputPreparationError("download", code)

    @staticmethod
    def _input_failure_result(
        *,
        request: SimulationStartRequest,
        error: InputPreparationError,
        job_name: str,
        terminal_status: str,
        logs_text: str,
    ) -> SimulationStartResult:
        timed_out = error.stage == "download" and error.code == "timeout"
        metrics = {
            "runtime": "rjob",
            "rjob_name": job_name,
            "rjob_status": terminal_status,
            "phase": "input_prepare",
            "input_prepare_stage": error.stage,
            "input_prepare_code": error.code,
            "logs_tail": tail(logs_text),
        }
        if timed_out:
            metrics["timeout_layer"] = "rjob_input"
        return SimulationStartResult(
            session_id=request.session_id,
            status="failed",
            total_reward=None,
            step_count=0,
            terminated=True,
            truncated=False,
            error_text="RJob input download timed out" if timed_out else str(error),
            metrics=metrics,
        )

    def _result_from_terminal_status(
        self,
        *,
        terminal_status: str,
        logs_text: str,
        lease: SimulationAgentLease,
        request: SimulationStartRequest,
        job_name: str,
    ) -> SimulationStartResult:
        result_mode = str(lease.result_mode or "json").strip().lower()
        if terminal_status in RJOB_SUCCEEDED_STATUSES and result_mode == "exit_code":
            return SimulationStartResult(
                session_id=request.session_id,
                status="succeeded",
                total_reward=None,
                step_count=0,
                terminated=True,
                truncated=False,
                metrics={
                    "runtime": "rjob",
                    "rjob_name": job_name,
                    "rjob_status": terminal_status,
                    "result_mode": result_mode,
                    "logs_tail": tail(logs_text),
                },
            )

        try:
            body = parse_result_output(logs_text)
            result = normalize_result(body, session_id=request.session_id)
            result_source = "stdout"
            artifact_source_path = ""
            stdout_parse_error = ""
        except Exception as exc:
            stdout_parse_error = str(exc)
            try:
                body, artifact_path = parse_result_artifact(request)
                result = normalize_result(body, session_id=request.session_id)
                result_source = "artifact"
                artifact_source_path = str(artifact_path)
            except Exception as artifact_exc:
                artifact_path_text = result_artifact_path(request)
                candidates = [str(path) for path in result_artifact_candidates(request, artifact_path_text)]
                error_text = (
                    f"RJob {job_name} finished with status={terminal_status}, "
                    f"but no SimulationStartResult JSON could be parsed: {stdout_parse_error}; "
                    f"artifact_error={artifact_exc}"
                )
                if candidates:
                    error_text += f"; artifact_candidates={candidates}"
                return SimulationStartResult(
                    session_id=request.session_id,
                    status="failed",
                    total_reward=None,
                    step_count=0,
                    terminated=True,
                    truncated=False,
                    error_text=error_text,
                    metrics={
                        "runtime": "rjob",
                        "rjob_name": job_name,
                        "rjob_status": terminal_status,
                        "result_artifact_path": artifact_path_text,
                        "logs_tail": tail(logs_text),
                    },
                )

        result.metrics = dict(result.metrics or {})
        result.metrics.update(
            {
                "runtime": "rjob",
                "rjob_name": job_name,
                "rjob_status": terminal_status,
                "logs_tail": tail(logs_text),
                "result_source": result_source,
            }
        )
        if artifact_source_path:
            result.metrics["result_artifact_path"] = artifact_source_path
        if stdout_parse_error:
            result.metrics["stdout_parse_error"] = stdout_parse_error

        if terminal_status in RJOB_FAILED_STATUSES and result.status == "succeeded":
            result.status = "failed"
            result.error_text = f"RJob {job_name} failed with status={terminal_status}"
        return result

    @staticmethod
    def _safe_json_for_log(value: Any) -> str:
        scrubbed = json.loads(json_for_log(value))
        if isinstance(scrubbed, dict):
            submit = scrubbed.get("submit")
            if isinstance(submit, dict):
                for key in ("access_key", "secret_key"):
                    if key in submit:
                        submit[key] = "***"
        return json_for_log(scrubbed)

    @staticmethod
    def _attach_timing_metrics(
        result: SimulationStartResult,
        *,
        trace: PerfTrace,
        timings_ms: Dict[str, float],
        submitted_name: str,
        terminal_status: str,
        status_poll_count: int,
    ) -> None:
        result.metrics = dict(result.metrics or {})
        result.metrics.update(
            {
                "runtime": "rjob",
                "rjob_trace_id": trace.trace_id,
                "rjob_started_at_utc": trace.started_at_utc,
                "rjob_name": submitted_name or result.metrics.get("rjob_name"),
                "rjob_status": terminal_status,
                "rjob_status_poll_count": status_poll_count,
                **timings_ms,
            }
        )


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 3)
