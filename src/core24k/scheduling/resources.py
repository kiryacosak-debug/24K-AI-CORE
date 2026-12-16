"""Deterministic capability and capacity scheduler.

This in-process implementation is suitable for local orchestration and as a
reference for a durable scheduler. Expired leases are fenced and their work is
re-queued; production deployments must persist the same transitions atomically.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from threading import RLock
from typing import Iterable
from uuid import uuid4


@dataclass(frozen=True)
class WorkerCapacity:
    worker_id: str
    device: str
    memory_mb: int
    max_concurrent: int
    capabilities: frozenset[str]
    healthy: bool = True

    def __post_init__(self) -> None:
        if not self.worker_id.strip() or self.device not in {"cpu", "cuda", "mps"}:
            raise ValueError("worker identity and supported device are required")
        if self.memory_mb < 0 or self.max_concurrent < 1:
            raise ValueError("invalid worker capacity")


@dataclass(frozen=True)
class ResourceRequest:
    request_id: str
    tenant_id: str
    operation: str
    memory_mb: int
    required_capabilities: frozenset[str] = frozenset()
    priority: int = 0
    submitted_at: float = 0.0
    attempt: int = 0
    max_attempts: int = 3

    def __post_init__(self) -> None:
        if not self.request_id.strip() or not self.tenant_id.strip() or not self.operation.strip():
            raise ValueError("request, tenant and operation are required")
        if self.memory_mb < 0 or not -100 <= self.priority <= 100:
            raise ValueError("invalid resource request")
        if self.attempt < 0 or self.max_attempts < 1 or self.attempt >= self.max_attempts:
            raise ValueError("invalid request attempt limits")


@dataclass(frozen=True)
class ResourceLease:
    lease_id: str
    request_id: str
    tenant_id: str
    worker_id: str
    memory_mb: int
    expires_at: float
    attempt: int = 0


class ResourceScheduler:
    """Capability scheduler with tenant quotas, lease renewal and retry recovery."""

    def __init__(
        self, *, lease_seconds: int = 120, max_active_per_tenant: int = 2,
    ) -> None:
        if not 1 <= lease_seconds <= 3600 or max_active_per_tenant < 1:
            raise ValueError("invalid scheduler limits")
        self.lease_seconds = lease_seconds
        self.max_active_per_tenant = max_active_per_tenant
        self._workers: dict[str, WorkerCapacity] = {}
        self._queue: dict[str, ResourceRequest] = {}
        self._leases: dict[str, ResourceLease] = {}
        self._leased_requests: dict[str, ResourceRequest] = {}
        self._failed: dict[str, ResourceRequest] = {}
        self._known_request_ids: set[str] = set()
        self._lock = RLock()

    def register_worker(self, worker: WorkerCapacity) -> None:
        with self._lock:
            self._workers[worker.worker_id] = worker

    def heartbeat_worker(self, worker_id: str, *, healthy: bool) -> None:
        with self._lock:
            worker = self._workers.get(worker_id)
            if worker is None:
                raise KeyError("worker not registered")
            self._workers[worker_id] = replace(worker, healthy=healthy)

    def submit(self, request: ResourceRequest) -> None:
        with self._lock:
            if request.request_id in self._known_request_ids:
                raise ValueError("duplicate resource request")
            self._known_request_ids.add(request.request_id)
            self._queue[request.request_id] = request

    def _active(self, now: float) -> list[ResourceLease]:
        expired = [
            lease_id for lease_id, lease in self._leases.items()
            if lease.expires_at <= now
        ]
        for lease_id in expired:
            lease = self._leases.pop(lease_id)
            request = self._leased_requests.pop(lease_id)
            if request.attempt + 1 < request.max_attempts:
                retry = replace(request, attempt=request.attempt + 1)
                self._queue[retry.request_id] = retry
            else:
                self._failed[request.request_id] = request
        return list(self._leases.values())

    def schedule(self, *, now: float) -> tuple[ResourceLease, ...]:
        """Allocate queued work in priority/FIFO order to the tightest fit."""
        with self._lock:
            active = self._active(now)
            allocated: list[ResourceLease] = []
            ordered = sorted(
                self._queue.values(),
                key=lambda item: (-item.priority, item.submitted_at, item.request_id),
            )
            for request in ordered:
                tenant_active = sum(lease.tenant_id == request.tenant_id for lease in active)
                if tenant_active >= self.max_active_per_tenant:
                    continue
                candidates = []
                for worker in self._workers.values():
                    worker_leases = [
                        lease for lease in active if lease.worker_id == worker.worker_id
                    ]
                    used = sum(lease.memory_mb for lease in worker_leases)
                    if not worker.healthy or len(worker_leases) >= worker.max_concurrent:
                        continue
                    if worker.memory_mb - used < request.memory_mb:
                        continue
                    if not request.required_capabilities.issubset(worker.capabilities):
                        continue
                    candidates.append((
                        worker.memory_mb - used - request.memory_mb,
                        len(worker_leases), worker.worker_id, worker,
                    ))
                if not candidates:
                    continue
                worker = min(candidates, key=lambda item: item[:3])[3]
                lease = ResourceLease(
                    str(uuid4()), request.request_id, request.tenant_id,
                    worker.worker_id, request.memory_mb,
                    now + self.lease_seconds, request.attempt,
                )
                self._leases[lease.lease_id] = lease
                self._leased_requests[lease.lease_id] = request
                active.append(lease)
                allocated.append(lease)
                del self._queue[request.request_id]
            return tuple(allocated)

    def renew(
        self, lease_id: str, *, tenant_id: str, worker_id: str, now: float,
    ) -> ResourceLease:
        """Extend a live lease; expired or foreign leases cannot be revived."""
        with self._lock:
            self._active(now)
            lease = self._leases.get(lease_id)
            if lease is None or lease.tenant_id != tenant_id or lease.worker_id != worker_id:
                raise LookupError("resource lease unavailable")
            renewed = replace(lease, expires_at=now + self.lease_seconds)
            self._leases[lease_id] = renewed
            return renewed

    def complete(self, lease_id: str, *, tenant_id: str, worker_id: str) -> None:
        """Acknowledge successful work using tenant and worker ownership."""
        with self._lock:
            lease = self._leases.get(lease_id)
            if lease is None or lease.tenant_id != tenant_id or lease.worker_id != worker_id:
                raise LookupError("resource lease unavailable")
            del self._leases[lease_id]
            del self._leased_requests[lease_id]

    def fail(
        self, lease_id: str, *, tenant_id: str, worker_id: str, retryable: bool,
    ) -> None:
        """Release failed work and either requeue it or move it to the failed set."""
        with self._lock:
            lease = self._leases.get(lease_id)
            if lease is None or lease.tenant_id != tenant_id or lease.worker_id != worker_id:
                raise LookupError("resource lease unavailable")
            request = self._leased_requests.pop(lease_id)
            del self._leases[lease_id]
            if retryable and request.attempt + 1 < request.max_attempts:
                retry = replace(request, attempt=request.attempt + 1)
                self._queue[retry.request_id] = retry
            else:
                self._failed[request.request_id] = request

    def release(self, lease_id: str, *, tenant_id: str) -> None:
        """Administrative release after the caller has handled the request."""
        with self._lock:
            lease = self._leases.get(lease_id)
            if lease is None or lease.tenant_id != tenant_id:
                raise LookupError("resource lease unavailable")
            del self._leases[lease_id]
            del self._leased_requests[lease_id]

    def failed_requests(self) -> tuple[ResourceRequest, ...]:
        with self._lock:
            return tuple(self._failed.values())

    def snapshot(self, *, now: float) -> dict[str, int]:
        with self._lock:
            active = self._active(now)
            return {
                "queued": len(self._queue),
                "active_leases": len(active),
                "healthy_workers": sum(worker.healthy for worker in self._workers.values()),
                "registered_workers": len(self._workers),
                "failed": len(self._failed),
            }
