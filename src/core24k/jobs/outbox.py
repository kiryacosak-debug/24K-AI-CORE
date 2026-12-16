"""Transactional dispatch bridge from user-visible jobs to resource workers."""
from __future__ import annotations

import json
import time
from threading import Event
from typing import Callable, Protocol

from core24k.jobs.engine import GenerationJob
from core24k.scheduling.resources import ResourceRequest


def resource_request_for_job(job: GenerationJob) -> dict[str, object]:
    """Build the immutable resource task envelope inside the job-create transaction."""
    payload = dict(job.payload)
    model_id = payload.get("model_id", "default")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("generation job requires a model identifier")
    input_refs: list[str] = []
    source = payload.get("source_asset_id")
    if source is not None:
        if not isinstance(source, str):
            raise ValueError("source asset reference must be text")
        input_refs.append(source)
    references = payload.get("reference_asset_ids", ())
    if references:
        if not isinstance(references, (list, tuple)) or any(not isinstance(item, str) for item in references):
            raise ValueError("reference asset identifiers must be a list of strings")
        input_refs.extend(references)
    # Keep profile scope in the private task payload; it is required by the
    # native backend to store the output under the same owner profile.
    parameters = {**payload, "profile_id": job.profile_id}
    return {
        "request_id": job.job_id,
        "tenant_id": job.tenant_id,
        "operation": job.operation.value,
        "memory_mb": 0,
        "required_capabilities": sorted({f"model:{model_id}", f"task:{job.operation.value}"}),
        "priority": 0,
        "submitted_at": job.created_at,
        "minimum_vram_mb": 0,
        "minimum_ram_mb": 0,
        "requires_gpu": False,
        "supported_devices": ["cpu", "cuda", "mps"],
        "max_attempts": job.max_attempts,
        "input_refs": list(dict.fromkeys(input_refs)),
        "parameters": parameters,
    }


class ResourceScheduler(Protocol):
    def submit(self, request: ResourceRequest) -> None: ...


class GenerationOutboxRepository(Protocol):
    def list_dispatched_resource_outbox(self, *, limit: int = 100) -> tuple[dict[str, str], ...]: ...
    def reconcile_resource_success(
        self, job_id: str, tenant_id: str, result_ref: str, *, now: float,
    ) -> bool: ...
    def reconcile_resource_failure(self, job_id: str, tenant_id: str, *, now: float) -> bool: ...
    def mark_resource_result_synced(self, event_id: str, *, now: float) -> None: ...
    def claim_resource_outbox(
        self, *, now: float, lease_seconds: int = 30, limit: int = 20,
    ) -> tuple[dict[str, object], ...]: ...
    def mark_resource_outbox_dispatched(self, event_id: str, lease_token: str, *, now: float) -> None: ...
    def retry_resource_outbox(
        self, event_id: str, lease_token: str, *, now: float,
        error_code: str, retry_delay: float, max_attempts: int = 12,
    ) -> None: ...


class GenerationResourceOutboxDispatcher:
    """At-least-once dispatcher; scheduler submission is idempotent by request ID."""

    def __init__(
        self,
        repository: GenerationOutboxRepository,
        scheduler: ResourceScheduler,
        *,
        clock: Callable[[], float] = time.time,
        lease_seconds: int = 30,
        max_attempts: int = 12,
    ) -> None:
        if not 1 <= lease_seconds <= 300 or not 1 <= max_attempts <= 100:
            raise ValueError("invalid outbox dispatcher limits")
        self.repository = repository
        self.scheduler = scheduler
        self.clock = clock
        self.lease_seconds = lease_seconds
        self.max_attempts = max_attempts

    def dispatch_once(self, *, limit: int = 20) -> int:
        now = float(self.clock())
        rows = self.repository.claim_resource_outbox(
            now=now, lease_seconds=self.lease_seconds, limit=limit,
        )
        dispatched = 0
        for row in rows:
            event_id = str(row["event_id"])
            lease_token = str(row["lease_token"])
            try:
                payload = row["payload"]
                if not isinstance(payload, dict):
                    raise ValueError("outbox payload must be an object")
                request = ResourceRequest(
                    request_id=str(payload["request_id"]),
                    tenant_id=str(payload["tenant_id"]),
                    operation=str(payload["operation"]),
                    memory_mb=int(payload["memory_mb"]),
                    required_capabilities=frozenset(str(item) for item in payload["required_capabilities"]),
                    priority=int(payload["priority"]),
                    submitted_at=float(payload["submitted_at"]),
                    minimum_vram_mb=int(payload["minimum_vram_mb"]),
                    minimum_ram_mb=int(payload["minimum_ram_mb"]),
                    requires_gpu=bool(payload["requires_gpu"]),
                    supported_devices=tuple(str(item) for item in payload["supported_devices"]),
                    max_attempts=int(payload["max_attempts"]),
                    input_refs=tuple(str(item) for item in payload["input_refs"]),
                    parameters=dict(payload["parameters"]),
                )
                self.scheduler.submit(request)
                self.repository.mark_resource_outbox_dispatched(
                    event_id, lease_token, now=float(self.clock()),
                )
                dispatched += 1
            except Exception:
                attempt = int(row["attempt"])
                delay = min(300.0, 2.0 ** min(max(attempt - 1, 0), 8))
                self.repository.retry_resource_outbox(
                    event_id, lease_token, now=float(self.clock()),
                    error_code="resource_dispatch_failed", retry_delay=delay,
                    max_attempts=self.max_attempts,
                )
        return dispatched


class GenerationResourceReconciler:
    """Mirror durable scheduler outcomes into the user-visible generation history."""

    def __init__(
        self,
        repository: GenerationOutboxRepository,
        scheduler: ResourceScheduler,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.repository = repository
        self.scheduler = scheduler
        self.clock = clock

    def reconcile_once(self, *, limit: int = 100) -> int:
        rows = self.repository.list_dispatched_resource_outbox(limit=limit)
        reconciled = 0
        for row in rows:
            try:
                event_id = str(row["event_id"])
                job_id = str(row["job_id"])
                tenant_id = str(row["tenant_id"])
                state = self.scheduler.get_status(job_id, tenant_id=tenant_id)
                now = float(self.clock())
                if state == "completed":
                    result = self.scheduler.get_result(job_id, tenant_id=tenant_id)
                    refs = result.get("result_refs", ())
                    if not refs or not isinstance(refs[0], str):
                        continue
                    applied = self.repository.reconcile_resource_success(
                        job_id, tenant_id, refs[0], now=now,
                    )
                elif state == "failed":
                    applied = self.repository.reconcile_resource_failure(
                        job_id, tenant_id, now=now,
                    )
                else:
                    continue
                if applied:
                    self.repository.mark_resource_result_synced(event_id, now=float(self.clock()))
                    reconciled += 1
            except Exception:
                # A transient database/network error leaves the outbox row eligible
                # for the next reconciliation pass; it is never marked synced early.
                continue
        return reconciled


class GenerationOutboxWorker:
    """Long-running gateway companion that dispatches and reconciles resource jobs."""

    def __init__(
        self,
        dispatcher: GenerationResourceOutboxDispatcher,
        reconciler: GenerationResourceReconciler | None = None,
        *,
        poll_interval_seconds: float = 0.5,
        batch_size: int = 20,
    ) -> None:
        if not 0.05 <= poll_interval_seconds <= 30 or not 1 <= batch_size <= 100:
            raise ValueError("invalid outbox worker polling configuration")
        self.dispatcher = dispatcher
        self.reconciler = reconciler
        self.poll_interval_seconds = poll_interval_seconds
        self.batch_size = batch_size
        self._stop = Event()

    def run_forever(self) -> None:
        self._stop.clear()
        while not self._stop.is_set():
            try:
                dispatched = self.dispatcher.dispatch_once(limit=self.batch_size)
                reconciled = (
                    self.reconciler.reconcile_once(limit=self.batch_size)
                    if self.reconciler is not None else 0
                )
            except Exception:
                dispatched = reconciled = 0
            if dispatched + reconciled == 0:
                self._stop.wait(self.poll_interval_seconds)

    def stop(self) -> None:
        self._stop.set()
