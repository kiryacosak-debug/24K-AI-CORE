"""Transactional dispatch bridge from user-visible jobs to resource workers."""
from __future__ import annotations

import json
import math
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


def _resource_request_from_payload(payload: object) -> ResourceRequest:
    """Decode persisted dispatch data without permissive Python type coercion."""
    if not isinstance(payload, dict):
        raise ValueError("outbox payload must be an object")
    required = {
        "request_id", "tenant_id", "operation", "memory_mb",
        "required_capabilities", "priority", "submitted_at",
        "minimum_vram_mb", "minimum_ram_mb", "requires_gpu",
        "supported_devices", "max_attempts", "input_refs", "parameters",
    }
    if set(payload) != required:
        raise ValueError("outbox payload fields do not match the resource request contract")
    for name in ("request_id", "tenant_id", "operation"):
        value = payload[name]
        if not isinstance(value, str) or not value.strip() or len(value) > 256:
            raise ValueError(name + " must be a bounded non-empty string")
    for name in ("memory_mb", "priority", "minimum_vram_mb", "minimum_ram_mb", "max_attempts"):
        if type(payload[name]) is not int:
            raise ValueError(name + " must be an integer")
    submitted_at = payload["submitted_at"]
    if isinstance(submitted_at, bool) or not isinstance(submitted_at, (int, float)) or not math.isfinite(submitted_at):
        raise ValueError("submitted_at must be finite")
    if type(payload["requires_gpu"]) is not bool:
        raise ValueError("requires_gpu must be a boolean")
    def string_sequence(name: str, allow_empty: bool) -> tuple[str, ...]:
        value = payload[name]
        if not isinstance(value, list) or (not allow_empty and not value):
            raise ValueError(name + " must be a valid list")
        if any(not isinstance(item, str) or not item.strip() or len(item) > 256 for item in value):
            raise ValueError(name + " must contain bounded non-empty strings")
        return tuple(value)
    capabilities = string_sequence("required_capabilities", True)
    devices = string_sequence("supported_devices", False)
    input_refs = string_sequence("input_refs", True)
    parameters = payload["parameters"]
    if not isinstance(parameters, dict) or any(not isinstance(key, str) for key in parameters):
        raise ValueError("parameters must be a JSON object with string keys")
    return ResourceRequest(
        request_id=payload["request_id"], tenant_id=payload["tenant_id"],
        operation=payload["operation"], memory_mb=payload["memory_mb"],
        required_capabilities=frozenset(capabilities), priority=payload["priority"],
        submitted_at=float(submitted_at), minimum_vram_mb=payload["minimum_vram_mb"],
        minimum_ram_mb=payload["minimum_ram_mb"], requires_gpu=payload["requires_gpu"],
        supported_devices=devices, max_attempts=payload["max_attempts"],
        input_refs=input_refs, parameters=parameters,
    )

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
        if type(lease_seconds) is not int or not 1 <= lease_seconds <= 300:
            raise ValueError("lease_seconds must be an integer between 1 and 300")
        if type(max_attempts) is not int or not 1 <= max_attempts <= 100:
            raise ValueError("max_attempts must be an integer between 1 and 100")
        self.repository = repository
        self.scheduler = scheduler
        self.clock = clock
        self.lease_seconds = lease_seconds
        self.max_attempts = max_attempts

    def dispatch_once(self, *, limit: int = 20) -> int:
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("dispatch limit must be an integer between 1 and 100")
        now = self.clock()
        if isinstance(now, bool) or not isinstance(now, (int, float)) or not math.isfinite(now):
            raise ValueError("outbox clock must return a finite timestamp")
        now = float(now)
        rows = self.repository.claim_resource_outbox(
            now=now, lease_seconds=self.lease_seconds, limit=limit,
        )
        dispatched = 0
        for row in rows:
            event_id = row.get("event_id")
            lease_token = row.get("lease_token")
            if (
                not isinstance(event_id, str) or not event_id.strip() or len(event_id) > 128
                or not isinstance(lease_token, str) or not lease_token.strip() or len(lease_token) > 256
            ):
                continue
            try:
                request = _resource_request_from_payload(row.get("payload"))
                self.scheduler.submit(request)
                completed_at = self.clock()
                if isinstance(completed_at, bool) or not isinstance(completed_at, (int, float)) or not math.isfinite(completed_at):
                    raise ValueError("outbox clock must return a finite timestamp")
                self.repository.mark_resource_outbox_dispatched(event_id, lease_token, now=float(completed_at))
                dispatched += 1
            except Exception:
                attempt = row.get("attempt")
                if type(attempt) is not int or attempt < 1:
                    attempt = self.max_attempts
                retry_at = self.clock()
                if isinstance(retry_at, bool) or not isinstance(retry_at, (int, float)) or not math.isfinite(retry_at):
                    raise ValueError("outbox clock must return a finite timestamp")
                delay = min(300.0, 2.0 ** min(max(attempt - 1, 0), 8))
                self.repository.retry_resource_outbox(event_id, lease_token, now=float(retry_at),
                    error_code="resource_dispatch_failed", retry_delay=delay, max_attempts=self.max_attempts)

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
