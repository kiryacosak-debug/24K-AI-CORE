"""Compute-aware planning; never pretends that optimization creates GPU capacity."""
from __future__ import annotations
from dataclasses import dataclass
from ..contracts import ResourceRequirements, ResourceProbe

@dataclass(frozen=True)
class ExecutionPlan:
    device: str
    precision: str
    attention_backend: str
    cpu_offload: bool
    reason: str

class InferencePlanner:
    def plan(self, requirements: ResourceRequirements, probe: ResourceProbe,
             *, preferred_precision: str = "bf16") -> ExecutionPlan:
        device = probe.device_type()
        if requirements.requires_gpu and device == "cpu":
            raise RuntimeError("no compatible GPU available")
        if probe.available_ram_mb() < requirements.minimum_ram_mb:
            raise RuntimeError("insufficient system RAM")
        if device == "cuda":
            if probe.available_vram_mb() < requirements.minimum_vram_mb:
                raise RuntimeError("insufficient VRAM; offload cannot be assumed safe")
            return ExecutionPlan(device, preferred_precision, "auto", False,
                                 "GPU capacity satisfies declared minimum")
        return ExecutionPlan(device, "fp32", "sdpa", False,
                             "CPU execution is allowed only for CPU-compatible components")
