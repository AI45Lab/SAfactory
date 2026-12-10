from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class SessionWrites:
    """Shared by the binding and its per-request metadata snapshots."""

    acknowledged: int = 0
    failed: bool = False
    last_success: dict[str, tuple[int, str]] = field(default_factory=dict)
    pending: set[asyncio.Task[None]] = field(default_factory=set)

    def acknowledge(self, record: GatewayTelemetryRecord, record_id: str) -> None:
        self.acknowledged += 1
        if record.status_code == 200 and not record.synthetic_stop and record.event_type == "gateway_inference":
            candidate = (record.seq_id, record_id)
            previous = self.last_success.get(record.requested_model)
            if previous is None or candidate > previous:
                self.last_success[record.requested_model] = candidate


@dataclass
class GatewaySessionBinding:
    session_id: str
    model: str
    upstream_base_url: str | None
    status: str
    last_seen_at: datetime
    job_id: str | None = None
    env_name: str | None = None
    group_id: str | None = None
    request_count: int = 0
    error_count: int = 0
    active_request_count: int = 0
    active_stream_count: int = 0
    first_seen_at: datetime | None = None
    closed_at: datetime | None = None
    close_reason: str | None = None
    close_completion_mode: str | None = None
    close_drained: bool | None = None
    close_telemetry_status: str | None = None
    llm_step_count: int = 0
    truncated: bool = False
    truncate_reason: str | None = None
    stop_response_sent: bool = False
    llm_step_count_by_model: dict[str, int] = field(default_factory=dict)
    truncated_models: dict[str, str] = field(default_factory=dict)
    stop_response_sent_models: set[str] = field(default_factory=set)
    dataset: Any = None
    environment_checked: bool = False
    environment_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False, compare=False)
    sub_job_id: str | None = None
    registration_checked: bool = False
    writes: SessionWrites = field(default_factory=SessionWrites, repr=False, compare=False)

    @property
    def all_steps_persisted(self) -> bool:
        return not self.writes.failed and self.writes.acknowledged == self.llm_step_count

    def write_receipt(self, model: str) -> dict[str, Any]:
        target = None
        state = "unknown"
        if (self.sub_job_id and self.environment_checked and self.status == "closed" and self.close_drained
                and self.close_completion_mode != "abort" and self.close_telemetry_status == "flushed"
                and self.all_steps_persisted):
            target = self.writes.last_success.get(model)
            state = "found" if target else "none"
        return {
            "job_id": self.job_id, "session_id": self.session_id, "sub_job_id": self.sub_job_id,
            "model": model, "target_state": state,
            "closed_at": int(self.closed_at.timestamp()) if self.closed_at else None,
            "step_id": target[0] if target else None,
            "record_id": target[1] if target else None,
        }

    def close(self, reason: str, closed_at: datetime) -> None:
        self.status = "closed"
        self.closed_at = closed_at
        self.close_reason = reason
        self.last_seen_at = closed_at

    def begin_close(self, reason: str, completion_mode: str, started_at: datetime, *, retry_abort: bool = False) -> bool:
        retry_drain = (
            retry_abort and completion_mode == "abort" and self.status == "closed"
            and (self.close_completion_mode != "abort" or self.close_drained is not True)
        )
        if self.status != "active" and not retry_drain:
            return False
        self.status = "closing"
        self.close_reason = reason
        self.close_completion_mode = completion_mode
        self.close_telemetry_status = "pending"
        self.last_seen_at = started_at
        return True

    def finish_close(self, *, drained: bool, telemetry_status: str, closed_at: datetime) -> None:
        self.status = "closed"
        self.closed_at = closed_at
        self.close_drained = drained
        self.close_telemetry_status = telemetry_status
        self.last_seen_at = closed_at

    def mark_truncated(self, reason: str, closed_at: datetime) -> None:
        self.truncated = True
        self.truncate_reason = reason
        self.close(reason, closed_at)

    def step_count_for(self, model: str) -> int:
        return self.llm_step_count_by_model.get(model, 0)

    def increment_step_count(self, model: str) -> int:
        next_count = self.step_count_for(model) + 1
        self.llm_step_count_by_model[model] = next_count
        self.llm_step_count += 1
        return next_count

    def mark_model_truncated(self, model: str, reason: str, truncated_at: datetime) -> None:
        self.truncated = True
        self.truncate_reason = reason
        self.truncated_models[model] = reason
        self.last_seen_at = truncated_at

    def is_model_truncated(self, model: str) -> bool:
        return model in self.truncated_models

    def model_truncate_reason(self, model: str) -> str | None:
        return self.truncated_models.get(model)

    def mark_model_stop_response_sent(self, model: str) -> None:
        self.stop_response_sent = True
        self.stop_response_sent_models.add(model)


@dataclass(frozen=True)
class GatewayRequestContext:
    request_id: str
    session_id: str
    requested_model: str
    endpoint: str
    is_stream: bool
    created_at: datetime
    llm_step_index: int | None = None
    synthetic_stop: bool = False
    # Supplied by the job/session URL.
    job_id: str | None = None
    telemetry_binding: GatewaySessionBinding | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class GatewayTelemetryRecord:
    event_type: str
    request_id: str
    session_id: str
    seq_id: int
    endpoint: str
    requested_model: str
    upstream_base_url: str | None
    status_code: int
    error_type: str | None
    error_text: str | None
    is_stream: bool
    retry_count: int
    request_bytes: int | None
    response_bytes: int | None
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    ttft_ms: float | None
    output_chunk_count: int | None
    output_bytes: int | None
    upstream_latency_ms: float | None
    gateway_overhead_ms: float | None
    total_latency_ms: float
    finish_reason: str | None
    client_cancelled: bool
    upstream_cancelled: bool
    redaction_policy: str
    payload_sampled: bool
    messages: list[dict[str, Any]]
    request: str
    request_method: str | None
    request_url: str | None
    request_headers: dict[str, str]
    response: str
    created_at: datetime
    completed_at: datetime
    llm_step_index: int | None = None
    max_steps: int = -1
    is_truncated: bool = False
    is_session_completed: bool = False
    truncate_reason: str | None = None
    synthetic_stop: bool = False
    job_id: str | None = None
