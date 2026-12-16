"""Capability-aware resource scheduler with bounded retries and expiring leases.

The in-process implementation is a deterministic policy engine. A shared durable
backend is a separate adapter and is required for multi-process/multi-host use.
"""
from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from uuid import uuid4


@dataclass(frozen=True)
class WorkerCapacity:
    worker_id: str
    device: str
    memory_mb: int
    max_concurrent: int
    capabilities: frozenset[str]
    healthy: bool = True
    available_ram_mb: int | None = None
    available_vram_mb: int | None = None

    def __post_init__(self) -> None:
        if not self.worker_id.strip() or self.device not in {"cpu", "cuda", "mps"}:
            raise ValueError("worker identity and supported device are required")
        if self.memory_mb < 0 or self.max_concurrent < 1:
            raise ValueError("invalid worker capacity")
        if self.available_ram_mb is not None and self.available_ram_mb < 0:
            raise ValueError("available RAM cannot be negative")
        if self.available_vram_mb is not None and self.available_vram_mb < 0:
            raise ValueError("available VRAM cannot be negative")
        if any(not item or item.strip() != item for item in self.capabilities):
            raise ValueError("worker capabilities must be normalized identifiers")

    @property
    def ram_capacity_mb(self) -> int:
        if self.available_ram_mb is not None:
            return self.available_ram_mb
        return self.memory_mb if self.device in {"cpu", "mps"} else 0

    @property
    def vram_capacity_mb(self) -> int:
        if self.available_vram_mb is not None:
            return self.available_vram_mb
        return self.memory_mb if self.device == "cuda" else 0


@dataclass(frozen=True)
class ResourceRequest:
    request_id: str
    tenant_id: str
    operation: str
    memory_mb: int
    required_capabilities: frozenset[str] = frozenset()
    priority: int = 0
    submitted_at: float = 0.0
    minimum_vram_mb: int = 0
    minimum_ram_mb: int = 0
    requires_gpu: bool = False
    supported_devices: tuple[str, ...] = ("cpu", "cuda", "mps")
    max_attempts: int = 3

    def __post_init__(self) -> None:
        if not self.request_id.strip() or not self.tenant_id.strip() or not self.operation.strip():
            raise ValueError("request, tenant and operation are required")
        if min(self.memory_mb, self.minimum_vram_mb, self.minimum_ram_mb) < 0:
            raise ValueError("resource requirements cannot be negative")
        if not -100 <= self.priority <= 100:
            raise ValueError("invalid request priority")
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        if not self.supported_devices or any(
            device not in {"cpu", "cuda", "mps"} for device in self.supported_devices
        ):
            raise ValueError("supported_devices must contain known devices")
        if len(set(self.supported_devices)) != len(self.supported_devices):
            raise ValueError("supported_devices must be unique")

    @classmethod
    def for_model(
        cls, request_id: str, tenant_id: str, model_id: str, task: str,
        requirements: object, *, priority: int = 0, submitted_at: float = 0.0,
        max_attempts: int = 3,
    ) -> "ResourceRequest":
        """Build a placement request from a verified model's resource contract."""
        devices = tuple(getattr(requirements, "supported_devices", ("cpu",)))
        requires_gpu = bool(getattr(requirements, "requires_gpu", False))
        if requires_gpu:
            devices = tuple(device for device in devices if device != "cpu")
        return cls(
            request_id=request_id,
            tenant_id=tenant_id,
            operation=str(task),
            memory_mb=0,
            required_capabilities=frozenset({
                f"model:{model_id}", f"task:{getattr(task, 'value', task)}"
            }),
            priority=priority,
            submitted_at=submitted_at,
            minimum_vram_mb=int(getattr(requirements, "minimum_vram_mb", 0)),
            minimum_ram_mb=int(getattr(requirements, "minimum_ram_mb", 0)),
            requires_gpu=requires_gpu,
            supported_devices=devices,
            max_attempts=max_attempts,
        )


@dataclass(frozen=True)
class ResourceLease:
    lease_id: str
    request_id: str
    tenant_id: str
    worker_id: str
    memory_mb: int
    expires_at: float
    attempt: int = 0
    ram_mb: int = 0
    vram_mb: int = 0


class ResourceScheduler:
    """In-process scheduler with tenant quotas, resource-aware placement and retries."""

    def __init__(self, *, lease_seconds: int = 120, max_active_per_tenant: int = 2) -> None:
        if not 1 <= lease_seconds <= 3600 or max_active_per_tenant < 1:
            raise ValueError("invalid scheduler limits")
        self.lease_seconds = lease_seconds
        self.max_active_per_tenant = max_active_per_tenant
        self._workers: dict[str, WorkerCapacity] = {}
        self._queue: dict[str, ResourceRequest] = {}
        self._leases: dict[str, ResourceLease] = {}
        self._attempts: dict[str, int] = {}
        self._failed: dict[str, ResourceRequest] = {}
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
                worker_id=worker.worker_id, device=worker.device,
                memory_mb=worker.memory_mb, max_concurrent=worker.max_concurrent,
                capabilities=worker.capabilities, healthy=healthy,
                available_ram_mb=worker.available_ram_mb,
                available_vram_mb=worker.available_vram_mb,
            )

    def submit(self, request: ResourceRequest) -> None:
        with self._lock:
            if (request.request_id in self._queue or request.request_id in self._failed
                    or any(x.request_id == request.request_id for x in self._leases.values())):
                raise ValueError("duplicate resource request")
            self._attempts.setdefault(request.request_id, 0)
            self._queue[request.request_id] = request

    def _active(self, now: float) -> list[ResourceLease]:
        expired = [key for key, lease in self._leases.items() if lease.expires_at <= now]
        for key in expired:
            lease = self._leases.pop(key)
            request = self._request_for_lease(lease)
            if request is None:
                continue
            next_attempt = lease.attempt + 1
            self._attempts[request.request_id] = next_attempt
            if next_attempt >= request.max_attempts:
                self._failed[request.request_id] = request
            else:
                self._queue[request.request_id] = request
        return list(self._leases.values())

    def _request_for_lease(self, lease: ResourceLease) -> ResourceRequest | None:
        # Keep the original request beside the lease while it is running.
        return self._running_requests.pop(lease.lease_id, None)

    def schedule(self, *, now: float) -> tuple[ResourceLease, ...]:
        with self._lock:
            if not hasattr(self, "_running_requests"):
                self._running_requests: dict[str, ResourceRequest] = {}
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
                    worker_leases = [lease for lease in active if lease.worker_id == worker.worker_id]
                    if not worker.healthy or len(worker_leases) >= worker.max_concurrent:
                        continue
                    if worker.device not in request.supported_devices:
                        continue
                    if request.requires_gpu and worker.device == "cpu":
                        continue
                    if not request.required_capabilities.issubset(worker.capabilities):
                        continue
                    used_generic = sum(lease.memory_mb for lease in worker_leases)
                    used_ram = sum(lease.ram_mb for lease in worker_leases)
                    used_vram = sum(lease.vram_mb for lease in worker_leases)
                    ram_need = request.minimum_ram_mb
                    vram_need = request.minimum_vram_mb
                    if worker.ram_capacity_mb - used_ram < ram_need:
                        continue
                    if worker.vram_capacity_mb - used_vram < vram_need:
                        continue
                    generic_capacity = worker.memory_mb - used_generic
                    if generic_capacity < request.memory_mb:
                        continue
                    remaining = (
                        worker.ram_capacity_mb - used_ram - ram_need
                        + worker.vram_capacity_mb - used_vram - vram_need
                        + generic_capacity - request.memory_mb
                    )
                    candidates.append((remaining, len(worker_leases), worker.worker_id, worker))
                if not candidates:
                    continue
                worker = min(candidates, key=lambda item: (item[0], item[1], item[2]))[3]
                ram_need = request.minimum_ram_mb
                vram_need = request.minimum_vram_mb
                lease = ResourceLease(
                    lease_id=str(uuid4()), request_id=request.request_id,
                    tenant_id=request.tenant_id, worker_id=worker.worker_id,
                    memory_mb=request.memory_mb, expires_at=now + self.lease_seconds,
                    attempt=self._attempts.get(request.request_id, 0),
                    ram_mb=ram_need, vram_mb=vram_need,
                )
                self._leases[lease.lease_id] = lease
                self._running_requests[lease.lease_id] = request
                active.append(lease)
                allocated.append(lease)
                self._queue.pop(request.request_id, None)
            return tuple(allocated)

    def _owned_lease(self, lease_id: str, *, tenant_id: str, worker_id: str | None = None) -> ResourceLease:
        lease = self._leases.get(lease_id)
        if lease is None or lease.tenant_id != tenant_id:
            raise LookupError("resource lease unavailable")
        if worker_id is not None and lease.worker_id != worker_id:
            raise LookupError("resource lease unavailable")
        return lease

    def renew(self, lease_id: str, *, tenant_id: str, worker_id: str, now: float) -> ResourceLease:
        with self._lock:
            lease = self._owned_lease(lease_id, tenant_id=tenant_id, worker_id=worker_id)
            if lease.expires_at <= now:
                self._active(now)
                raise LookupError("resource lease expired")
            renewed = ResourceLease(
                lease.lease_id, lease.request_id, lease.tenant_id, lease.worker_id,
                lease.memory_mb, now + self.lease_seconds, lease.attempt,
                lease.ram_mb, lease.vram_mb,
            )
            self._leases[lease_id] = renewed
            return renewed

    def complete(self, lease_id: str, *, tenant_id: str, worker_id: str) -> None:
        with self._lock:
            self._owned_lease(lease_id, tenant_id=tenant_id, worker_id=worker_id)
            del self._leases[lease_id]
            self._running_requests.pop(lease_id, None)

    def fail(self, lease_id: str, *, tenant_id: str, worker_id: str, retryable: bool) -> None:
        with self._lock:
            lease = self._owned_lease(lease_id, tenant_id=tenant_id, worker_id=worker_id)
            request = self._running_requests.pop(lease_id)
            del self._leases[lease_id]
            if retryable:
                next_attempt = lease.attempt + 1
                self._attempts[request.request_id] = next_attempt
                if next_attempt < request.max_attempts:
                    self._queue[request.request_id] = request
                else:
                    self._failed[request.request_id] = request
            else:
                self._failed[request.request_id] = request

    def release(self, lease_id: str, *, tenant_id: str) -> None:
        with self._lock:
            lease = self._leases.get(lease_id)
            if lease is None or lease.tenant_id != tenant_id:
                raise LookupError("resource lease unavailable")
            del self._leases[lease_id]
            self._running_requests.pop(lease_id, None)

    def failed_requests(self) -> tuple[ResourceRequest, ...]:
        with self._lock:
            return tuple(self._failed[key] for key in sorted(self._failed))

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
