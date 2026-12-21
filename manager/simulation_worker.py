from __future__ import annotations

import asyncio
import inspect
import logging
import math
import random
import time
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import Any, Dict, Optional

from core.data_manager.load_yaml import materialize_dataset_env_params
from core.data_manager.contracts import SessionContext
from core.data_manager.manager import DataManager
from core.perf_trace import PerfTrace
from core.runtime_metadata import SAFACTORY_INTERNAL_ENV_KEY, strip_internal_env_params
from evaluator.eval_types import (
    TRUNCATED_NO_REWARD_SCORE,
    EvalRequest,
    EvalResult,
    EvalStatus,
)
from evaluator.gateway_client import GatewayClient
from evaluator.reward_committer import RewardCommitter, RewardTarget
from evaluator.rule_evaluator import discover_rule_eval_spec
from evaluator.service import EvaluationService

from .agent_start_client import AgentStartClient
from .session_lifecycle import complete_latest_session_step
from .simulation_lease_pool import SimulationLeasePool
from .types import (
    SimulationAgentLease,
    SimulationRunConfig,
    SimulationRunSummary,
    SimulationStartRequest,
    SimulationStartResult,
)

log = logging.getLogger("manager.simulation_worker")

# Timeouts enforced by the episode runners around the whole runner process,
# as opposed to the limits a runner applies to its own agent.
OUTER_TIMEOUT_LAYERS = frozenset({"docker_exec", "sandbox_command", "rjob_wait_terminal"})


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


@dataclass(frozen=True, slots=True)
class _StoredResult:
    status: str
    total_reward: Optional[float]


class _SimulationCircuitBreaker:
    _TIMEOUT_MARKERS = (
        "timed out",
        "timeoutexpired",
        "command timed out",
        "docker exec timed out",
    )

    def __init__(self, cfg: SimulationRunConfig) -> None:
        self.enabled = bool(cfg.circuit_breaker_enabled)
        self.window = max(1, int(cfg.circuit_breaker_window or 1))
        self.min_samples = max(1, min(self.window, int(cfg.circuit_breaker_min_samples or 1)))
        self.failure_rate_threshold = min(1.0, max(0.0, float(cfg.circuit_breaker_failure_rate)))
        self.timeout_rate_threshold = min(1.0, max(0.0, float(cfg.circuit_breaker_timeout_rate)))
        self.consecutive_timeout_limit = max(1, int(cfg.circuit_breaker_consecutive_timeouts or 1))
        self.consecutive_empty_input_limit = max(
            1, int(cfg.circuit_breaker_consecutive_empty_inputs or 1)
        )
        self._samples: deque[tuple[bool, bool]] = deque(maxlen=self.window)
        self._consecutive_timeouts = 0
        self._consecutive_empty_inputs = 0
        self._opened = asyncio.Event()
        self._reason = ""
        self._lock = asyncio.Lock()

    def is_open(self) -> bool:
        return self._opened.is_set()

    def reason(self) -> str:
        return self._reason

    async def wait_open(self) -> None:
        await self._opened.wait()

    async def record(self, result: SimulationStartResult) -> bool:
        if not self.enabled or self._opened.is_set():
            return False
        if result.truncated or str(result.status or "").lower() == "truncated":
            return False

        failed = str(result.status or "").lower() != "succeeded"
        timed_out = self._is_timeout(result)
        empty_input = self._is_empty_input(result)
        async with self._lock:
            if self._opened.is_set():
                return False
            self._samples.append((failed, timed_out))
            self._consecutive_timeouts = self._consecutive_timeouts + 1 if timed_out else 0
            self._consecutive_empty_inputs = (
                self._consecutive_empty_inputs + 1 if empty_input else 0
            )

            reason = self._evaluate_locked()
            if not reason:
                return False
            self._reason = reason
            self._opened.set()
            return True

    def _evaluate_locked(self) -> str:
        if self._consecutive_empty_inputs >= self.consecutive_empty_input_limit:
            return f"empty_inputs={self._consecutive_empty_inputs}"
        if self._consecutive_timeouts >= self.consecutive_timeout_limit:
            return f"consecutive_timeouts={self._consecutive_timeouts}"

        sample_count = len(self._samples)
        if sample_count < self.min_samples:
            return ""

        failures = sum(1 for failed, _ in self._samples if failed)
        timeouts = sum(1 for _, timed_out in self._samples if timed_out)
        failure_rate = failures / sample_count
        timeout_rate = timeouts / sample_count
        if failure_rate >= self.failure_rate_threshold:
            return (
                f"failure_rate={failure_rate:.3f} "
                f"threshold={self.failure_rate_threshold:.3f} samples={sample_count}"
            )
        if timeout_rate >= self.timeout_rate_threshold:
            return (
                f"timeout_rate={timeout_rate:.3f} "
                f"threshold={self.timeout_rate_threshold:.3f} samples={sample_count}"
            )
        return ""

    @classmethod
    def _is_empty_input(cls, result: SimulationStartResult) -> bool:
        metrics = result.metrics if isinstance(result.metrics, dict) else {}
        return str(metrics.get("input_prepare_code") or "").strip() == "empty_s3_task_prefix"

    @classmethod
    def _is_timeout(cls, result: SimulationStartResult) -> bool:
        if bool(result.truncated):
            return True
        metrics = result.metrics if isinstance(result.metrics, dict) else {}
        if str(metrics.get("timeout_layer") or "").strip():
            return True
        if str(metrics.get("input_prepare_code") or "").strip() == "timeout":
            return True
        text = " ".join(
            [
                str(result.error_text or ""),
                str(metrics.get("error") or ""),
                str(metrics.get("error_text") or ""),
            ]
        ).lower()
        return any(marker in text for marker in cls._TIMEOUT_MARKERS)


class SimulationWorkerGroup:
    def __init__(
        self,
        lease_pool: SimulationLeasePool,
        data_manager: DataManager,
        agent_start_client: AgentStartClient,
        cfg: SimulationRunConfig,
        gateway_client: GatewayClient | None = None,
        evaluation_service: EvaluationService | None = None,
        reward_committer: RewardCommitter | None = None,
    ) -> None:
        self.lease_pool = lease_pool
        self.data_manager = data_manager
        self.agent_start_client = agent_start_client
        self.cfg = cfg
        self.gateway_client = gateway_client
        self.evaluation_service = evaluation_service
        self.reward_committer = reward_committer
        self.worker_count = self._derive_worker_count()
        self._results: Dict[str, _StoredResult] = {}
        self._circuit_breaker = _SimulationCircuitBreaker(cfg)

    async def run_all(self) -> SimulationRunSummary:
        log.info(
            "simulation workers starting: warm_pool_size=%d workers=%d",
            self.lease_pool.pool_size,
            self.worker_count,
        )
        tasks = [
            asyncio.create_task(self._worker_loop(worker_id), name=f"simulation-worker-{worker_id}")
            for worker_id in range(self.worker_count)
        ]
        cancelled = False
        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            cancelled = True
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        except Exception:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

        results = self._results
        pool_stalled = getattr(self.lease_pool, "stop_reason", "") == "pool_stalled"

        if not results:
            return SimulationRunSummary(
                job_id=self.cfg.job_id,
                status="failed_pool_stalled" if pool_stalled else "failed_no_episodes",
                total_episodes=0,
                succeeded_episodes=0,
                truncated_episodes=0,
                failed_episodes=0,
                cancelled=cancelled,
                results={},
            )

        succeeded = sum(1 for result in results.values() if result.status == "succeeded")
        truncated = sum(1 for result in results.values() if result.status == "truncated")
        failed = len(results) - succeeded - truncated
        if cancelled:
            status = "cancelled"
        elif pool_stalled:
            status = "failed_pool_stalled"
        elif failed:
            status = "completed_with_failures"
        elif truncated:
            status = "completed_with_truncations"
        else:
            status = "succeeded"
        return SimulationRunSummary(
            job_id=self.cfg.job_id,
            status=status,
            total_episodes=len(results),
            succeeded_episodes=succeeded,
            truncated_episodes=truncated,
            failed_episodes=failed,
            cancelled=cancelled,
            results={key: result.total_reward for key, result in results.items()},
        )

    async def _worker_loop(self, worker_id: int) -> None:
        while True:
            trace = PerfTrace(
                "simulation_worker.episode",
                logger=log,
                context={
                    "job_id": self.cfg.job_id,
                    "worker_id": worker_id,
                },
            )
            with trace.span("acquire_lease"):
                lease = await self._acquire_lease_or_stop(worker_id)
            if lease is None:
                log.debug("worker=%d: lease pool exhausted", worker_id)
                trace.emit_summary(
                    status="lease_pool_exhausted",
                    circuit_breaker_reason=self._circuit_breaker.reason() or None,
                )
                return

            agent_key = f"{lease.agent_name}_{lease.agent_id}"
            evaluation_requested = self.cfg.evaluation_enabled or (
                str(lease.env_params.get("reward_source") or "").strip().lower() == "runner"
            )
            trace.update_context(
                agent_key=agent_key,
                agent_name=lease.agent_name,
                agent_id=lease.agent_id,
                group_id=lease.group_id,
                row_id=lease.row_id,
                runtime=lease.runtime,
                resource_name=lease.resource_name or lease.container_name or lease.container_id,
                reuse_container=lease.reuse_container,
                evaluation_enabled=evaluation_requested,
            )
            started = time.perf_counter()
            session: SessionContext | None = None
            result: SimulationStartResult | None = None
            release_reusable: bool | None = None
            cancelled = False
            gateway_finalized: bool | None = True if self.gateway_client is None else None
            try:
                log.debug(
                    "worker=%d acquired agent=%s runtime=%s resource=%s reuse=%s",
                    worker_id,
                    agent_key,
                    lease.runtime,
                    lease.resource_name or lease.container_name or lease.container_id,
                    lease.reuse_container,
                )
                with trace.span("create_session"):
                    session = await self._create_session(lease)
                trace.update_context(session_id=session.session_id)
                request = self._build_start_request(lease, session, worker_id)
                trace.mark(
                    "start_request_built",
                    max_steps=request.max_steps,
                    storage_type=request.storage_type,
                    record_mode=request.record_mode,
                )
                with trace.span("agent_rollout"):
                    result = await self._run_one_episode(lease, session, request, worker_id)
                metrics = result.metrics if isinstance(result.metrics, dict) else {}
                self._normalize_timeout_status(result)
                trace.update_context(
                    rollout_status=result.status,
                    rollout_steps=result.step_count,
                    rollout_reward=result.total_reward,
                    rollout_truncated=result.truncated,
                )
                # Evaluators receive the native payload; only committed scores
                # belong in the worker summary and the released lease result.
                start_result = replace(result)
                result.total_reward = None
                completion_mode = self._gateway_completion_mode(result)
                trace.update_context(gateway_completion_mode=completion_mode)
                reward_target = None
                if self.gateway_client is not None:
                    require_flush = (
                        self.cfg.storage_type == "cloud"
                        and completion_mode == "seal"
                        and (evaluation_requested or result.truncated)
                    )
                    with trace.span("gateway_finalize"):
                        gateway_finalized = await self._finalize_gateway_session(
                            result.session_id,
                            rollout_status=result.status,
                            completion_mode=completion_mode,
                            worker_id=worker_id,
                            agent_key=agent_key,
                            trace=trace,
                            require_flush=require_flush,
                        )
                    if require_flush and not gateway_finalized:
                        with trace.span("gateway_reward_recovery"):
                            reward_target = await self._recover_cloud_reward_target(
                                result.session_id, **self._reward_route(lease),
                            )
                        if reward_target is not None:
                            gateway_finalized = True

                if not gateway_finalized:
                    result.status = "failed"
                    result.truncated = False
                    result.error_text = result.error_text or "gateway session finalization failed"
                    release_reusable = False
                elif completion_mode == "abort":
                    release_reusable = False
                elif result.truncated and not evaluation_requested:
                    # Nothing graded this session, so there is no score to keep.
                    await self._commit_truncated_without_reward(
                        result,
                        lease,
                        trace,
                        reward_target=reward_target,
                        artifacts={"metrics": dict(result.metrics or {})},
                    )
                    release_reusable = False
                elif evaluation_requested:
                    if self.evaluation_service is None or self.reward_committer is None:
                        raise RuntimeError("evaluation service and reward committer are required for scoring")
                    with trace.span("eval_discover_rule"):
                        public_env_params = strip_internal_env_params(lease.env_params)
                        eval_spec = discover_rule_eval_spec(
                            agent_name=lease.agent_name,
                            env_root=self.cfg.agent_root,
                        )
                    trace.mark("eval_spec_resolved", eval_spec_found=eval_spec is not None)
                    if eval_spec is not None:
                        log.debug(
                            "worker=%d agent=%s rule evaluator resolved: %s",
                            worker_id,
                            agent_key,
                            eval_spec.eval_id,
                        )
                    else:
                        log.debug("worker=%d agent=%s has no rule evaluator; skip evaluation", worker_id, agent_key)

                    if eval_spec is not None:
                        eval_request = EvalRequest(
                            job_id=self.cfg.job_id,
                            session_id=result.session_id,
                            lease=lease,
                            start_result=start_result,
                            env_params=public_env_params,
                            eval_spec=eval_spec,
                        )
                        with trace.span("evaluation_service"):
                            eval_result = await self.evaluation_service.evaluate(eval_request)
                        trace.update_context(
                            eval_status=eval_result.status,
                            eval_score=eval_result.normalized_score_10,
                        )
                        if eval_result.status == "succeeded":
                            if result.truncated:
                                # Score the verifier result but keep is_truncated=True.
                                eval_result = replace(
                                    eval_result, status=EvalStatus.TRUNCATED.value
                                )
                            with trace.span("reward_commit"):
                                await self.reward_committer.commit(
                                    session_id=result.session_id,
                                    eval_result=eval_result,
                                    reward_target=reward_target,
                                    **self._reward_route(lease),
                                )
                            result.total_reward = eval_result.normalized_score_10
                            with trace.span("mark_environment_finished"):
                                await self._finish_scored_environment(lease, eval_result)
                        elif result.truncated:
                            # The session ran to the inner limit but produced
                            # no score: keep the trajectory as truncated.
                            await self._commit_truncated_without_reward(
                                result,
                                lease,
                                trace,
                                reward_target=reward_target,
                                artifacts=dict(eval_result.artifacts or {}),
                                eval_reason=eval_result.error_text or eval_result.reason,
                            )
                        else:
                            result.status = "failed"
                            result.error_text = eval_result.error_text or eval_result.reason
                        release_reusable = result.status == "succeeded" and eval_result.status == "succeeded"
                    elif result.truncated:
                        await self._commit_truncated_without_reward(
                            result,
                            lease,
                            trace,
                            reward_target=reward_target,
                            artifacts={"metrics": dict(result.metrics or {})},
                            eval_reason=(
                                f"rule evaluator not found for environment {lease.agent_name!r}"
                            ),
                        )
                        release_reusable = False
                    else:
                        result.status = "failed"
                        result.error_text = (
                            f"rule evaluator not found for environment {lease.agent_name!r}"
                        )
                        release_reusable = False
                else:
                    await complete_latest_session_step(
                        self.data_manager,
                        session_id=result.session_id,
                        job_id=self.cfg.job_id,
                        llm_model=self.cfg.llm_model,
                    )
                    await self.data_manager.mark_environment_finished(lease.agent_id)
                    release_reusable = None

                with trace.span("store_result"):
                    self._results[agent_key] = _StoredResult(result.status, result.total_reward)
            except asyncio.CancelledError:
                cancelled = True
                release_reusable = False
                trace.update_context(error_type="CancelledError", error="worker task cancelled")
                raise
            except Exception as exc:
                trace.update_context(error_type=type(exc).__name__, error=str(exc))
                log.warning("worker=%d agent=%s failed before summary: %s", worker_id, agent_key, exc, exc_info=True)
                if result is None:
                    result = SimulationStartResult(
                        session_id=session.session_id if session is not None else lease.agent_id,
                        status="failed",
                        total_reward=None,
                        step_count=0,
                        terminated=True,
                        truncated=False,
                        error_text=str(exc),
                        metrics={},
                    )
                else:
                    # A failed session is never truncated; keep the rollout's
                    # own reason (for example the timeout) next to this error.
                    previous = str(result.error_text or "").strip()
                    result.status = "failed"
                    result.truncated = False
                    result.error_text = f"{previous}; {exc}" if previous else str(exc)
                release_reusable = False
                with trace.span("store_failed_result"):
                    self._results[agent_key] = _StoredResult(result.status, result.total_reward)
            finally:
                try:
                    if self.gateway_client is not None and session is not None:
                        if gateway_finalized is None:
                            await self._finalize_gateway_session(
                                session.session_id,
                                rollout_status=result.status if result is not None else "cancelled",
                                completion_mode="abort",
                                worker_id=worker_id,
                                agent_key=agent_key,
                                trace=trace,
                            )
                        await self._clean_gateway_session(session.session_id)
                    if result is not None:
                        with trace.span("record_circuit_result"):
                            await self._record_circuit_result(result, worker_id=worker_id, agent_key=agent_key)
                    with trace.span("lease_pool_done"):
                        await self.lease_pool.done(lease, result, reusable=release_reusable)
                except Exception as exc:
                    trace.update_context(release_error_type=type(exc).__name__, release_error=str(exc))
                    log.exception("worker=%d agent=%s critical error in lease_pool.done()", worker_id, agent_key)
                if cancelled:
                    trace.update_context(final_status="cancelled")
                    trace.emit_summary(status="cancelled")

            elapsed = time.perf_counter() - started
            if result is not None:
                trace.update_context(
                    final_status=result.status,
                    final_reward=result.total_reward,
                    final_step_count=result.step_count,
                )
            trace.emit_summary(status=result.status if result is not None else "failed")
            log.info(
                "worker=%d agent=%s finished status=%s reward=%s time=%.2fs",
                worker_id,
                agent_key,
                result.status,
                result.total_reward,
                elapsed,
            )

    async def _acquire_lease_or_stop(self, worker_id: int) -> SimulationAgentLease | None:
        del worker_id
        if self._circuit_breaker.is_open():
            return None
        return await self.lease_pool.acquire()

    async def _record_circuit_result(
        self,
        result: SimulationStartResult,
        *,
        worker_id: int,
        agent_key: str,
    ) -> None:
        opened = await self._circuit_breaker.record(result)
        if not opened:
            return
        reason = self._circuit_breaker.reason()
        log.error(
            "worker=%d agent=%s opened simulation circuit breaker: %s; stopping pool refills and draining active work",
            worker_id,
            agent_key,
            reason,
        )
        await self.lease_pool.stop_refills(reason=f"circuit_breaker:{reason}")

    async def _run_one_episode(
        self,
        lease: SimulationAgentLease,
        session: SessionContext,
        request: SimulationStartRequest,
        worker_id: int,
    ) -> SimulationStartResult:
        try:
            result = await self.agent_start_client.start(lease, request)
        except Exception as exc:
            log.warning(
                "worker=%d runtime=%s env=%s agent_id=%s start failed: %s",
                worker_id,
                lease.runtime,
                lease.agent_name,
                lease.agent_id,
                exc,
            )
            result = SimulationStartResult(
                session_id=session.session_id,
                status="failed",
                total_reward=None,
                step_count=0,
                terminated=True,
                truncated=False,
                error_text=str(exc),
                metrics={},
            )

        if result.status != "succeeded":
            log.warning(
                "worker=%d runtime=%s env=%s agent_id=%s returned status=%s error=%s",
                worker_id,
                lease.runtime,
                lease.agent_name,
                lease.agent_id,
                result.status,
                self._tail(result.error_text or ""),
            )

        return result

    async def _finalize_gateway_session(
        self,
        session_id: str,
        *,
        rollout_status: str,
        completion_mode: str,
        worker_id: int,
        agent_key: str,
        trace: PerfTrace | None = None,
        require_flush: bool = False,
    ) -> bool | None:
        """Return None only when no close response arrived and cleanup should retry."""
        if self.gateway_client is None:
            return True
        reason = {
            "complete": "rollout_finished",
            "seal": "rollout_sealed",
            "abort": "system_error",
        }[completion_mode]
        try:
            with trace.span("gateway_close_session") if trace is not None else nullcontext():
                receipt = await self.gateway_client.close_session(
                    session_id,
                    reason=reason,
                    completion_mode=completion_mode,
                )
            if require_flush and not (
                isinstance(receipt, dict)
                and receipt.get("status") == "closed"
                and receipt.get("session_id", session_id) == session_id
                and receipt.get("completion_mode", completion_mode) == completion_mode
                and receipt.get("drained") is True
                and receipt.get("telemetry_status") == "flushed"
                and not receipt.get("client_timed_out")
            ):
                log.warning("Unconfirmed gateway close, checking Landing tail: session=%s", session_id)
                return False
            return True
        except Exception as exc:
            log.warning(
                "worker=%d agent=%s gateway session finalization failed; preserving rollout status=%s "
                "session_id=%s error=%s",
                worker_id,
                agent_key,
                rollout_status,
                session_id,
                exc,
            )
            return None

    async def _recover_cloud_reward_target(self, session_id: str, sub_job_id: str) -> RewardTarget | None:
        """Only a fresh tail read after a confirmed seal can authorize a reward."""
        assert self.gateway_client is not None and self.reward_committer is not None
        expected = None
        backoff_s = getattr(self.cfg, "gateway_close_retry_backoff_s", 10.0)
        for attempt in range(3):
            delay = min(40.0, backoff_s * 2**attempt)
            await asyncio.sleep(delay * random.uniform(1.0, 1.2))
            try:
                status = await self.gateway_client.get_session_status(session_id)
            except Exception as exc:
                log.warning("Gateway status unavailable: session=%s error=%r", session_id, exc)
                status = None

            # Every failed seal must read the tail, even when the status request failed.
            target = await self.reward_committer.read_latest_success_target(session_id, sub_job_id)
            if not isinstance(status, dict):
                continue
            if status.get("close_telemetry_status") == "failed":
                log.warning("Gateway telemetry failed: session=%s", session_id)
                return None
            if not (
                status.get("status") == "closed"
                and status.get("session_id", session_id) == session_id
                and status.get("job_id", self.cfg.job_id) == self.cfg.job_id
                and status.get("close_completion_mode") == "seal"
                and status.get("close_drained") is True
                and status.get("close_telemetry_status") == "flushed"
                and not status.get("active_request_count")
                and not status.get("active_stream_count")
            ):
                continue
            expected = expected or await self.reward_committer.gateway_target(session_id)
            if target is not None and (expected is None or target == expected):
                log.info(
                    "Recovered cloud reward: session=%s step=%d attempt=%d",
                    session_id, target.step_id, attempt + 1,
                )
                return target
        log.warning("Cloud reward recovery exhausted: session=%s", session_id)
        return None

    async def _clean_gateway_session(self, session_id: str) -> None:
        if self.gateway_client is None:
            return
        try:
            cleaned = await self.gateway_client.clean_session(session_id)
            log.info(
                "gateway session cleaned after worker completion: session_id=%s status=%s",
                session_id,
                cleaned.get("status") if isinstance(cleaned, dict) else "cleaned",
            )
        except Exception as exc:
            log.warning(
                "gateway session clean failed after worker completion: session_id=%s error=%s",
                session_id,
                exc,
            )

    @staticmethod
    def _normalize_timeout_status(result: SimulationStartResult) -> None:
        """Make ``status`` and ``truncated`` agree after a rollout.

        An outer timeout (``timeout_layer`` set by the docker/sandbox/rjob
        episode runner) stopped the whole runner, so without a numeric reward
        nothing about the session is known and it is a failure. Every other
        truncation comes from the runner itself and stays truncated, with or
        without a reward.
        """
        metrics = result.metrics if isinstance(result.metrics, dict) else {}
        outer_timeout = str(metrics.get("timeout_layer") or "") in OUTER_TIMEOUT_LAYERS
        truncated = (
            bool(result.truncated)
            or str(result.status or "").strip().lower() == "truncated"
        )
        if outer_timeout and _finite_float(result.total_reward) is None:
            result.status = "failed"
            result.truncated = False
            result.error_text = result.error_text or "outer timeout without a reward"
        elif outer_timeout or truncated:
            result.status = "truncated"
            result.truncated = True

    async def _finish_scored_environment(self, lease: SimulationAgentLease, evaluation: EvalResult) -> None:
        threshold = getattr(self.cfg, "stop_after_success_score", None)
        if threshold is None or self.cfg.storage_type != "cloud" or evaluation.status != EvalStatus.SUCCEEDED.value:
            await self.data_manager.mark_environment_finished(lease.agent_id)
            return

        passed = evaluation.normalized_score_10 >= threshold
        await self.data_manager.mark_environment_finished(lease.agent_id, is_successed=passed)
        if not passed or not lease.group_id.strip():
            return

        # The session and its score are durable. Retry only the group update.
        for attempt in range(1, 4):
            try:
                await self.data_manager.mark_group_finished(lease.group_id)
                return
            except Exception:
                if attempt == 3:
                    log.exception(
                        "Could not finish group after %d attempts: job=%s group=%s",
                        attempt, self.cfg.job_id, lease.group_id,
                    )
                    return
                await asyncio.sleep(0.25 * attempt)

    def _reward_route(self, lease: SimulationAgentLease) -> dict[str, str]:
        if self.cfg.storage_type != "cloud":
            return {}
        internal = lease.env_params.get(SAFACTORY_INTERNAL_ENV_KEY, {})
        return {"sub_job_id": internal.get("sub_job_id") or self.cfg.job_id}

    async def _commit_truncated_without_reward(
        self,
        result: SimulationStartResult,
        lease: SimulationAgentLease,
        trace: PerfTrace,
        *,
        artifacts: dict[str, Any],
        eval_reason: str | None = None,
        reward_target: RewardTarget | None = None,
    ) -> None:
        """Commit a truncated session that has no score as TRUNCATED_NO_REWARD_SCORE."""
        if self.reward_committer is None:
            raise RuntimeError("reward committer is required for truncated sessions")
        reason = result.error_text or "agent rollout was truncated"
        if eval_reason:
            reason = f"{reason}; {eval_reason}"
        with trace.span("reward_commit_truncated"):
            await self.reward_committer.commit(
                session_id=result.session_id,
                reward_target=reward_target,
                eval_result=EvalResult(
                    session_id=result.session_id,
                    status=EvalStatus.TRUNCATED.value,
                    normalized_score_10=TRUNCATED_NO_REWARD_SCORE,
                    reason=reason,
                    artifacts=artifacts,
                ),
                **self._reward_route(lease),
            )
        result.total_reward = TRUNCATED_NO_REWARD_SCORE
        with trace.span("mark_environment_finished"):
            await self.data_manager.mark_environment_finished(lease.agent_id)

    @staticmethod
    def _gateway_completion_mode(result: SimulationStartResult) -> str:
        metrics = result.metrics if isinstance(result.metrics, dict) else {}
        if result.truncated or result.status == "truncated":
            return "seal"
        if str(metrics.get("rjob_status") or "") in {"Failed", "Stopped", "Killed"}:
            return "abort"
        if result.status == "succeeded":
            return "seal"
        return "abort"

    def _build_start_request(
        self,
        lease: SimulationAgentLease,
        session: SessionContext,
        worker_id: int,
    ) -> SimulationStartRequest:
        storage_config: Dict[str, Any] = {}
        if self.cfg.storage_type == "sqlite":
            storage_config["db_url"] = self.cfg.db_url
        public_env_params = materialize_dataset_env_params(
            strip_internal_env_params(lease.env_params)
        )

        return SimulationStartRequest(
            job_id=self.cfg.job_id,
            session_id=session.session_id,
            group_id=lease.group_id,
            gateway_base_url=self.cfg.gateway_base_url,
            model=self.cfg.llm_model,
            temperature=self.cfg.llm_temperature,
            max_steps=self.cfg.max_steps,
            storage_type=self.cfg.storage_type,
            env_params=public_env_params,
            storage_config=storage_config,
            agent_start_timeout_s=self.cfg.agent_start_timeout_s,
            record_mode="agent_runtime",
            agent_name=lease.agent_name,
            agent_id=lease.agent_id,
            metadata={
                "worker_id": worker_id,
                "row_id": lease.row_id,
                "image": lease.image,
                "runtime": lease.runtime,
                "resource_id": lease.resource_id,
                "resource_name": lease.resource_name,
                "container_id": lease.container_id,
                "container_name": lease.container_name,
                "workdir": lease.workdir,
                "reuse_container": lease.reuse_container,
                "agent_name": lease.agent_name,
                "agent_id": lease.agent_id,
                "env_params": strip_internal_env_params(lease.env_params),
            },
        )

    async def _create_session(self, lease: SimulationAgentLease) -> SessionContext:
        maybe_session = self.data_manager.create_session(
            env_id=lease.agent_id,
            env_name=lease.agent_name,
            llm_model=self.cfg.llm_model,
            group_id=lease.group_id,
            job_id=self.cfg.job_id,
        )
        if inspect.isawaitable(maybe_session):
            return await maybe_session
        return maybe_session

    def _derive_worker_count(self) -> int:
        worker_count = max(1, int(getattr(self.lease_pool, "pool_size", 1) or 1))
        if self.cfg.max_workers is not None:
            worker_count = max(1, min(worker_count, int(self.cfg.max_workers)))
        return worker_count

    @staticmethod
    def _tail(value: str, limit: int = 1000) -> str:
        return (value or "").strip()[-int(limit):]
