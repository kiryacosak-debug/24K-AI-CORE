import pytest

from core24k.inference.hardware_probe import GPUDevice, HardwareSnapshot
from core24k.scheduling import (
    ResourceRequest, ResourceScheduler, WorkerAgent, WorkerAgentConfig,
)


class FixedProbe:
    def __init__(self, value):
        self.value = value

    def probe(self):
        if isinstance(self.value, Exception):
            raise self.value
        return self.value


def snapshot(*, gpus=(), ram=4096):
    return HardwareSnapshot(
        platform_name="test", architecture="x86_64", cpu_name="test cpu",
        logical_cpu_count=8, total_ram_mb=8192, available_ram_mb_value=ram,
        total_disk_mb=100000, available_disk_mb=50000, gpus=tuple(gpus),
    )


def test_agent_registers_measured_cuda_memory_and_declared_capabilities():
    scheduler = ResourceScheduler()
    gpu = GPUDevice(0, "test GPU", "cuda", 12000, 7000)
    agent = WorkerAgent(
        WorkerAgentConfig("node-gpu", 2, frozenset({"image", "bf16"})),
        FixedProbe(snapshot(gpus=(gpu,))), scheduler,
    )
    heartbeat = agent.heartbeat()
    assert heartbeat.device == "cuda"
    assert heartbeat.memory_mb == 7000
    assert heartbeat.capabilities == frozenset({"image", "bf16"})
    scheduler.submit(ResourceRequest(
        "job-1", "tenant-a", "image", 6500, frozenset({"image", "bf16"}),
    ))
    lease = scheduler.schedule(now=1)[0]
    assert lease.worker_id == "node-gpu"


def test_cpu_agent_advertises_available_ram_without_fake_vram():
    scheduler = ResourceScheduler()
    agent = WorkerAgent(
        WorkerAgentConfig("node-cpu", 1, frozenset({"text", "cpu"})),
        FixedProbe(snapshot(ram=3072)), scheduler,
    )
    heartbeat = agent.heartbeat()
    assert heartbeat.device == "cpu"
    assert heartbeat.memory_mb == 3072
    assert heartbeat.available_vram_mb == 0


def test_mps_uses_unified_system_memory_not_fake_vram():
    scheduler = ResourceScheduler()
    gpu = GPUDevice(0, "Apple Metal", "mps", 0, 0)
    agent = WorkerAgent(
        WorkerAgentConfig("node-mac", 1, frozenset({"image"})),
        FixedProbe(snapshot(gpus=(gpu,), ram=2048)), scheduler,
    )
    heartbeat = agent.heartbeat()
    assert heartbeat.device == "mps"
    assert heartbeat.memory_mb == 2048
    assert heartbeat.available_vram_mb == 0


def test_probe_failure_withdraws_previously_registered_worker():
    scheduler = ResourceScheduler()
    probe = FixedProbe(snapshot())
    agent = WorkerAgent(
        WorkerAgentConfig("node-a", 1, frozenset({"image"})), probe, scheduler,
    )
    agent.heartbeat()
    probe.value = RuntimeError("probe unavailable")
    with pytest.raises(RuntimeError, match="probe unavailable"):
        agent.heartbeat()
    assert scheduler.snapshot(now=1)["healthy_workers"] == 0


def test_capabilities_are_explicit_and_normalized():
    with pytest.raises(ValueError, match="normalized"):
        WorkerAgentConfig("node-a", 1, frozenset({"image ", ""}))
