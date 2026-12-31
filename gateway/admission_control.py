from __future__ import annotations

import asyncio
from dataclasses import dataclass

from gateway.models import GatewayRequestContext, GatewaySessionBinding


@dataclass
class AdmissionRejected(Exception):
    reason: str
    status_code: int


class AdmissionController:
    def __init__(self) -> None:
        self.draining = False
        self._lock = asyncio.Lock()
        self._active_streams = 0
        self._request_acquired: set[str] = set()
        self.accepted_total = 0
        self.rejected_total = 0

    async def acquire_request(
        self,
        ctx: GatewayRequestContext,
        binding: GatewaySessionBinding,
    ) -> int:
        """Track an active request and allocate its per-model step atomically."""
        async with self._lock:
            if binding.status != "active":
                self.rejected_total += 1
                raise AdmissionRejected(f"session is {binding.status}", 409)
            if self.draining:
                self.rejected_total += 1
                raise AdmissionRejected("gateway is draining", 503)

            if ctx.is_stream:
                self._active_streams += 1
                binding.active_stream_count += 1
            binding.active_request_count += 1
            self._request_acquired.add(ctx.request_id)
            self.accepted_total += 1
            return binding.increment_step_count(ctx.requested_model)

    async def release(
        self,
        ctx: GatewayRequestContext | None,
        binding: GatewaySessionBinding | None,
    ) -> None:
        if ctx is None:
            return
        async with self._lock:
            if ctx.request_id not in self._request_acquired:
                return
            self._request_acquired.remove(ctx.request_id)
            if ctx.is_stream:
                self._active_streams -= 1
                if binding is not None:
                    binding.active_stream_count -= 1
            if binding is not None:
                binding.active_request_count -= 1

    async def snapshot(self) -> dict[str, int | bool]:
        async with self._lock:
            return {
                "draining": self.draining,
                "inflight_requests": len(self._request_acquired),
                "active_streams": self._active_streams,
                "accepted_total": self.accepted_total,
                "rejected_total": self.rejected_total,
            }
