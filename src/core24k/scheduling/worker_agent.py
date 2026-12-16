"""Local worker agent: publish measured host capacity to the CORE scheduler.

Capabilities are deployment declarations, never guessed from a device name.
The agent is intentionally transport-neutral; remote deployments can carry the
same immutable heartbeat payload over an authenticated channel.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from core24k.inference.hardware_probe import HardwareSnapshot
from .resources import ResourceScheduler, WorkerCapacity


class HardwareProbe(Protocol):
    def probe(self) -> HardwareSnapshot: ...


@dataclass(frozen=True)
class WorkerAgentConfig:
    worker_id: str
    max_concurrent: int
    capabilities: frozenset[str]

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
    """Refresh measured capacity and register it with a local scheduler."""

    def __init__(
        self,
        config: WorkerAgentConfig,
        probe: HardwareProbe,
        scheduler: ResourceScheduler,
    ) -> None:
        self.config = config
        self.probe = probe
        self.scheduler = scheduler
        self._registered = False
        self._last_heartbeat: WorkerHeartbeat | None = None

    @property
    def last_heartbeat(self) -> WorkerHeartbeat | None:
        return self._last_heartbeat

    @staticmethod
    def _schedulable_memory(snapshot: HardwareSnapshot) -> int:
        # CUDA/ROCm jobs must fit on one physical GPU. CPU and MPS workers
        # advertise available system RAM; MPS has unified memory, not VRAM.
        if snapshot.device_type() == "cuda":
            return snapshot.available_vram_mb()
        return snapshot.available_ram_mb()

    def heartbeat(self) -> WorkerHeartbeat:
        """Probe and publish capacity; a failed probe withdraws the worker."""
        try:
            snapshot = self.probe.probe()
            memory_mb = self._schedulable_memory(snapshot)
            heartbeat = WorkerHeartbeat(
                worker_id=self.config.worker_id,
                device=snapshot.device_type(),
                memory_mb=memory_mb,
                logical_cpu_count=snapshot.logical_cpu_count,
                available_ram_mb=snapshot.available_ram_mb(),
                available_vram_mb=snapshot.available_vram_mb(),
                capabilities=self.config.capabilities,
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
        ))
        self._registered = True
        self._last_heartbeat = heartbeat
        return heartbeat

    def withdraw(self) -> None:
        """Stop receiving new work without deleting active scheduler leases."""
        if self._registered:
            self.scheduler.heartbeat_worker(self.config.worker_id, healthy=False)
        self._last_heartbeat = None
