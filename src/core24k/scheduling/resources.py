"""Deterministic capability and capacity scheduler.

This is a policy/reference implementation. Production deployments must back leases
with a shared durable store and report real device telemetry from worker agents.
"""
from __future__ import annotations
from dataclasses import dataclass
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
    def __post_init__(self) -> None:
        if not self.request_id.strip() or not self.tenant_id.strip() or not self.operation.strip():
            raise ValueError("request, tenant and operation are required")
        if self.memory_mb < 0 or not -100 <= self.priority <= 100:
            raise ValueError("invalid resource request")

@dataclass(frozen=True)
class ResourceLease:
    lease_id: str
    request_id: str
    tenant_id: str
    worker_id: str
    memory_mb: int
    expires_at: float

class ResourceScheduler:
    """In-process scheduler with tenant concurrency caps and expiring worker leases."""
    def __init__(self, *, lease_seconds: int = 120, max_active_per_tenant: int = 2) -> None:
        if not 1 <= lease_seconds <= 3600 or max_active_per_tenant < 1:
            raise ValueError("invalid scheduler limits")
        self.lease_seconds = lease_seconds
        self.max_active_per_tenant = max_active_per_tenant
        self._workers: dict[str, WorkerCapacity] = {}
        self._queue: dict[str, ResourceRequest] = {}
        self._leases: dict[str, ResourceLease] = {}
        self._lock = RLock()

    def register_worker(self, worker: WorkerCapacity) -> None:
        with self._lock:
            self._workers[worker.worker_id] = worker

    def heartbeat_worker(self, worker_id: str, *, healthy: bool) -> None:
        with self._lock:
            worker = self._workers.get(worker_id)
            if worker is None:
                raise KeyError("worker not registered")
            self._workers[worker_id] = WorkerCapacity(
                worker.worker_id, worker.device, worker.memory_mb,
                worker.max_concurrent, worker.capabilities, healthy,
            )

    def submit(self, request: ResourceRequest) -> None:
        with self._lock:
            if request.request_id in self._queue or any(x.request_id == request.request_id for x in self._leases.values()):
                raise ValueError("duplicate resource request")
            self._queue[request.request_id] = request

    def _active(self, now: float) -> list[ResourceLease]:
        expired = [key for key, lease in self._leases.items() if lease.expires_at <= now]
        for key in expired:
            del self._leases[key]
        return list(self._leases.values())

    def schedule(self, *, now: float) -> tuple[ResourceLease, ...]:
        """Allocate as many queued requests as possible in priority/FIFO order."""
        with self._lock:
            active = self._active(now)
            allocated: list[ResourceLease] = []
            for request in sorted(self._queue.values(), key=lambda x: (-x.priority, x.submitted_at, x.request_id)):
                tenant_active = sum(1 for x in active if x.tenant_id == request.tenant_id)
                if tenant_active >= self.max_active_per_tenant:
                    continue
                candidates = []
                for worker in self._workers.values():
                    worker_leases = [x for x in active if x.worker_id == worker.worker_id]
                    used = sum(x.memory_mb for x in worker_leases)
                    if not worker.healthy or len(worker_leases) >= worker.max_concurrent:
                        continue
                    if worker.memory_mb - used < request.memory_mb:
                        continue
                    if not request.required_capabilities.issubset(worker.capabilities):
                        continue
                    candidates.append((worker.memory_mb - used - request.memory_mb, len(worker_leases), worker.worker_id, worker))
                if not candidates:
                    continue
                worker = min(candidates, key=lambda x: (x[0], x[1], x[2]))[3]
                lease = ResourceLease(str(uuid4()), request.request_id, request.tenant_id,
                                      worker.worker_id, request.memory_mb, now + self.lease_seconds)
                self._leases[lease.lease_id] = lease
                active.append(lease)
                allocated.append(lease)
                del self._queue[request.request_id]
            return tuple(allocated)

    def release(self, lease_id: str, *, tenant_id: str) -> None:
        with self._lock:
            lease = self._leases.get(lease_id)
            if lease is None or lease.tenant_id != tenant_id:
                raise LookupError("resource lease unavailable")
            del self._leases[lease_id]

    def snapshot(self, *, now: float) -> dict[str, int]:
        with self._lock:
            active = self._active(now)
            return {"queued": len(self._queue), "active_leases": len(active),
                    "healthy_workers": sum(1 for x in self._workers.values() if x.healthy),
                    "registered_workers": len(self._workers)}
