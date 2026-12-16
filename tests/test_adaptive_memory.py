import pytest

from core24k.inference.adaptive_memory import (
    AdaptiveMemoryPlanner,
    ComponentMemoryDemand,
    MemoryPlan,
    MemoryPolicy,
    MemorySnapshot,
    MemoryStrategy,
)


def test_selects_gpu_resident_when_full_working_set_fits():
    plan = AdaptiveMemoryPlanner().plan(
        ComponentMemoryDemand(1000, 500, 100, minimum_ram_mb=200),
        MemorySnapshot(4096, 4096, device="cuda"),
    )
    assert plan.strategy is MemoryStrategy.GPU_RESIDENT
    assert plan.estimated_transfer_seconds == 0.0


def test_selects_grouped_prefetch_only_when_transfer_is_bounded():
    demand = ComponentMemoryDemand(
        weights_mb=6000, activation_peak_mb=800, workspace_mb=200,
        prefetch_group_mb=1000, estimated_transfer_mb=500,
    )
    planner = AdaptiveMemoryPlanner(MemoryPolicy(max_transfer_seconds=3.0))
    snapshot = MemorySnapshot(8192, 2500, device="cuda")
    accepted = planner.plan(demand, snapshot, transfer_bandwidth_mb_s=200)
    rejected = planner.plan(demand, snapshot, transfer_bandwidth_mb_s=100)
    assert accepted.strategy is MemoryStrategy.GPU_GROUPED_PREFETCH
    assert accepted.estimated_transfer_seconds == 2.5
    assert rejected.strategy is MemoryStrategy.REJECT


def test_cpu_fallback_requires_explicit_compatibility_and_capacity():
    demand = ComponentMemoryDemand(1000, 500, 100, cpu_compatible=True)
    plan = AdaptiveMemoryPlanner().plan(demand, MemorySnapshot(4096, 0, device="cpu"))
    assert plan.strategy is MemoryStrategy.CPU_ONLY


def test_does_not_claim_offload_can_rescue_missing_host_memory():
    demand = ComponentMemoryDemand(
        6000, 800, 200, prefetch_group_mb=1000, estimated_transfer_mb=100,
    )
    plan = AdaptiveMemoryPlanner().plan(
        demand, MemorySnapshot(1024, 2500, device="cuda"),
        transfer_bandwidth_mb_s=1000,
    )
    assert plan.strategy is MemoryStrategy.REJECT


def test_rejects_non_finite_bandwidth_and_invalid_policy():
    demand = ComponentMemoryDemand(6000, 800, 200, prefetch_group_mb=1000,
                                   estimated_transfer_mb=100)
    plan = AdaptiveMemoryPlanner().plan(
        demand, MemorySnapshot(8192, 2500, device="cuda"),
        transfer_bandwidth_mb_s=float("inf"),
    )
    assert plan.strategy is MemoryStrategy.REJECT
    with pytest.raises(ValueError):
        MemoryPolicy(vram_reserve_fraction=1.0)
