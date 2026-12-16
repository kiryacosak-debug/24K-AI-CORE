"""Local worker agent publishing measured capacity and live registry capabilities."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

from core24k.inference.hardware_probe import HardwareSnapshot
from .resources import ResourceScheduler, WorkerCapacity


class HardwareProbe(Protocol):
    def probe(self) -> HardwareSnapshot: ...


class WorkerSchedulerBackend(Protocol):
    def register_worker(self, worker: WorkerCapacity, **kwargs: object) -> None: ...
    def heartbeat_worker(self, worker_id: str, *, healthy: bool, **kwargs: object) -> None: ...


@dataclass(frozen=True)
class WorkerAgentConfig:
    worker_id: str
    max_concurrent: int
    capabilities: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not self.worker_id.strip():
            raise ValueError("worker_id is required")
        if self.max_concurrent < 1:
            raise ValueError("max_concurrent must be positive")
        if any(not item or item.strip() != item for item in self.capabilities):
            raise ValueError("capabilities must be non-empty normalized identifiers")


@dataclass(frozen=True)
class WorkerHeartbeat:
    worker_id: str
    device: str
    memory_mb: int
    logical_cpu_count: int
    available_ram_mb: int
    available_vram_mb: int
    capabilities: frozenset[str]
    healthy: bool
    platform_name: str
    architecture: str


class WorkerAgent:
    """Refresh measured capacity and derive schedulable models from a live registry.

    The capability provider is called on every heartbeat, so disabling or removing
    a model stops the worker from advertising that model without restarting it.
    """

    def __init__(
        self,
        config: WorkerAgentConfig,
        probe: HardwareProbe,
        scheduler: WorkerSchedulerBackend,
        capability_provider: Callable[[str], frozenset[str]] | None = None,
    ) -> None:
        self.config = config
        self.probe = probe
        self.scheduler = scheduler
        self.capability_provider = capability_provider
        self._registered = False
        self._last_heartbeat: WorkerHeartbeat | None = None

    @property
    def last_heartbeat(self) -> WorkerHeartbeat | None:
        return self._last_heartbeat

    @staticmethod
    def _schedulable_memory(snapshot: HardwareSnapshot) -> int:
        if snapshot.device_type() == "cuda":
            return snapshot.available_vram_mb()
        return snapshot.available_ram_mb()

    def heartbeat(self) -> WorkerHeartbeat:
        try:
            snapshot = self.probe.probe()
            capabilities = set(self.config.capabilities)
            if self.capability_provider is not None:
                capabilities.update(self.capability_provider(snapshot.device_type()))
            heartbeat = WorkerHeartbeat(
                worker_id=self.config.worker_id,
                device=snapshot.device_type(),
                memory_mb=self._schedulable_memory(snapshot),
                logical_cpu_count=snapshot.logical_cpu_count,
                available_ram_mb=snapshot.available_ram_mb(),
                available_vram_mb=snapshot.available_vram_mb(),
                capabilities=frozenset(capabilities),
                healthy=True,
                platform_name=snapshot.platform_name,
                architecture=snapshot.architecture,
            )
        except Exception:
            if self._registered:
                self.scheduler.heartbeat_worker(self.config.worker_id, healthy=False)
            self._last_heartbeat = None
            raise

        self.scheduler.register_worker(WorkerCapacity(
            worker_id=heartbeat.worker_id,
            device=heartbeat.device,
            memory_mb=heartbeat.memory_mb,
            max_concurrent=self.config.max_concurrent,
            capabilities=heartbeat.capabilities,
            healthy=True,
            available_ram_mb=heartbeat.available_ram_mb,
            available_vram_mb=heartbeat.available_vram_mb,
        ))
        self._registered = True
        self._last_heartbeat = heartbeat
        return heartbeat

    def withdraw(self) -> None:
        if self._registered:
            self.scheduler.heartbeat_worker(self.config.worker_id, healthy=False)
        self._last_heartbeat = None
