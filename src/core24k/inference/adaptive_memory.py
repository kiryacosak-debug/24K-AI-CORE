"""Deterministic memory-tier planning for CORE inference components.

This module makes admission decisions from measured/provided capacity snapshots.
It does not probe hardware or move tensors; platform probes and executors remain
separate adapters so planning can be tested without GPUs or privileged access.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math


class MemoryStrategy(str, Enum):
    GPU_RESIDENT = "gpu_resident"
    GPU_GROUPED_PREFETCH = "gpu_grouped_prefetch"
    CPU_ONLY = "cpu_only"
    REJECT = "reject"


@dataclass(frozen=True)
class MemorySnapshot:
    """Free memory reported by a trusted platform probe, in MiB."""

    free_ram_mb: int
    free_vram_mb: int = 0
    free_disk_mb: int = 0
    device: str = "cpu"

    def __post_init__(self) -> None:
        if min(self.free_ram_mb, self.free_vram_mb, self.free_disk_mb) < 0:
            raise ValueError("memory capacities cannot be negative")
        if not self.device.strip():
            raise ValueError("device is required")


@dataclass(frozen=True)
class ComponentMemoryDemand:
    """Peak working-set requirements for one inference component."""

    weights_mb: int
    activation_peak_mb: int
    workspace_mb: int
    minimum_ram_mb: int = 0
    prefetch_group_mb: int = 0
    estimated_transfer_mb: int = 0
    cpu_compatible: bool = False

    def __post_init__(self) -> None:
        values = (
            self.weights_mb,
            self.activation_peak_mb,
            self.workspace_mb,
            self.minimum_ram_mb,
            self.prefetch_group_mb,
            self.estimated_transfer_mb,
        )
        if min(values) < 0:
            raise ValueError("component memory requirements cannot be negative")
        if self.prefetch_group_mb > self.weights_mb:
            raise ValueError("prefetch group cannot exceed component weights")


@dataclass(frozen=True)
class MemoryPolicy:
    """Safety margins and latency limits used for deterministic admission."""

    ram_reserve_fraction: float = 0.15
    vram_reserve_fraction: float = 0.10
    max_transfer_seconds: float = 8.0

    def __post_init__(self) -> None:
        for name, value in (
            ("ram_reserve_fraction", self.ram_reserve_fraction),
            ("vram_reserve_fraction", self.vram_reserve_fraction),
        ):
            if not math.isfinite(value) or not 0.0 <= value < 1.0:
                raise ValueError(f"{name} must be finite and in [0, 1)")
        if not math.isfinite(self.max_transfer_seconds) or self.max_transfer_seconds < 0:
            raise ValueError("max_transfer_seconds must be finite and non-negative")


@dataclass(frozen=True)
class MemoryPlan:
    strategy: MemoryStrategy
    usable_ram_mb: int
    usable_vram_mb: int
    estimated_transfer_seconds: float | None
    reason: str


class AdaptiveMemoryPlanner:
    """Chooses a safe execution tier; never treats offload as free capacity."""

    def __init__(self, policy: MemoryPolicy | None = None) -> None:
        self.policy = policy or MemoryPolicy()

    @staticmethod
    def _usable(free_mb: int, reserve_fraction: float) -> int:
        return max(0, math.floor(free_mb * (1.0 - reserve_fraction)))

    def plan(
        self,
        demand: ComponentMemoryDemand,
        snapshot: MemorySnapshot,
        *,
        transfer_bandwidth_mb_s: float | None = None,
    ) -> MemoryPlan:
        policy = self.policy
        ram = self._usable(snapshot.free_ram_mb, policy.ram_reserve_fraction)
        vram = self._usable(snapshot.free_vram_mb, policy.vram_reserve_fraction)
        base_ram = max(demand.minimum_ram_mb, demand.workspace_mb)

        # The complete working set must fit in the GPU tier to avoid paging.
        resident_vram = demand.weights_mb + demand.activation_peak_mb + demand.workspace_mb
        if snapshot.device.lower() in {"cuda", "rocm", "xpu", "mps", "metal"}:
            if resident_vram <= vram and base_ram <= ram:
                return MemoryPlan(
                    MemoryStrategy.GPU_RESIDENT, ram, vram, 0.0,
                    "complete component working set fits within reserved GPU and RAM budgets",
                )

            # Grouped prefetch is viable only when one group plus activations fits,
            # the non-resident weights fit in host RAM, and transfer cost is bounded.
            group = demand.prefetch_group_mb
            host_weights = max(0, demand.weights_mb - group)
            grouped_vram = group + demand.activation_peak_mb + demand.workspace_mb
            if (
                group > 0
                and grouped_vram <= vram
                and host_weights + base_ram <= ram
                and demand.estimated_transfer_mb > 0
                and transfer_bandwidth_mb_s is not None
                and math.isfinite(transfer_bandwidth_mb_s)
                and transfer_bandwidth_mb_s > 0
            ):
                transfer_seconds = demand.estimated_transfer_mb / transfer_bandwidth_mb_s
                if transfer_seconds <= policy.max_transfer_seconds:
                    return MemoryPlan(
                        MemoryStrategy.GPU_GROUPED_PREFETCH, ram, vram,
                        transfer_seconds,
                        "one prefetch group fits and estimated transfer latency is within policy",
                    )

        # CPU fallback is explicit: a component must declare CPU compatibility.
        cpu_working_set = demand.weights_mb + demand.activation_peak_mb + demand.workspace_mb
        if demand.cpu_compatible and cpu_working_set <= ram:
            return MemoryPlan(
                MemoryStrategy.CPU_ONLY, ram, vram, None,
                "component declares CPU compatibility and its full working set fits in RAM",
            )

        return MemoryPlan(
            MemoryStrategy.REJECT, ram, vram, None,
            "no execution tier satisfies memory, compatibility, and transfer constraints",
        )
