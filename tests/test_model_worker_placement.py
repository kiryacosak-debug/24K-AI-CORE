import hashlib
import pytest

from core24k.contracts import (
    ComponentLicense, EngineCapabilities, GenerationResult, Modality,
    ModelInfo, ResourceRequirements, TaskType,
)
from core24k.factory.manifest import ModelManifest
from core24k.inference.hardware_probe import GPUDevice, HardwareSnapshot
from core24k.registry.models import VerifiedModelRegistry
from core24k.scheduling import ResourceScheduler, WorkerAgent, WorkerAgentConfig


class FixedProbe:
    def probe(self):
        return HardwareSnapshot(
            platform_name="test", architecture="x86_64", cpu_name="test",
            logical_cpu_count=8, total_ram_mb=16000, available_ram_mb_value=8000,
            total_disk_mb=100000, available_disk_mb=50000,
            gpus=(GPUDevice(0, "test GPU", "cuda", 8000, 4000),),
        )


class FakeEngine:
    def __init__(self, info):
        self.info = info
        self.capabilities = EngineCapabilities("test-engine", info.modality, info.tasks)

    def supports(self, task):
        return task in self.info.tasks

    def generate(self, request):
        return GenerationResult("unused", self.info.model_id, "succeeded")


def verified_registry(tmp_path):
    license_record = ComponentLicense(
        name="test", version="1", license_id="MIT",
        source_url="https://example.com/license", artifact_kind="test",
        reviewed=True, commercial_use_approved=True,
    )
    requirements = ResourceRequirements(
        minimum_vram_mb=3000, minimum_ram_mb=1000,
        requires_gpu=True, supported_devices=("cuda",),
    )
    info = ModelInfo(
        model_id="native-image", version="1",
        tasks=(TaskType.TEXT_TO_IMAGE,), modality=Modality.IMAGE,
        code_license=license_record, weights_license=license_record,
        resources=requirements,
    )
    checkpoint = tmp_path / "weights.bin"
    checkpoint.write_bytes(b"verified test weights")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    manifest = ModelManifest(
        model_id=info.model_id, version=info.version, tasks=info.tasks,
        code=license_record, weights=license_record,
        resources=requirements, checkpoint_sha256=digest,
    )
    registry = VerifiedModelRegistry()
    registry.register(manifest, checkpoint, FakeEngine(info))
    return registry


def test_registry_exports_only_enabled_models_for_compatible_device(tmp_path):
    registry = verified_registry(tmp_path)
    assert "model:native-image" in registry.worker_capabilities("cuda")
    assert "task:text_to_image" in registry.worker_capabilities("cuda")
    assert registry.worker_capabilities("cpu") == frozenset()
    registry.set_enabled("native-image", enabled=False)
    assert registry.worker_capabilities("cuda") == frozenset()
    with pytest.raises(PermissionError, match="disabled"):
        registry.resource_request("job-disabled", "tenant", "native-image", TaskType.TEXT_TO_IMAGE)


def test_worker_heartbeat_refreshes_capabilities_from_live_registry(tmp_path):
    registry = verified_registry(tmp_path)
    scheduler = ResourceScheduler()
    agent = WorkerAgent(
        WorkerAgentConfig("gpu-worker", 1), FixedProbe(), scheduler,
        capability_provider=registry.worker_capabilities,
    )
    first = agent.heartbeat()
    assert "model:native-image" in first.capabilities
    registry.set_enabled("native-image", enabled=False)
    second = agent.heartbeat()
    assert "model:native-image" not in second.capabilities


def test_verified_model_requirements_drive_automatic_worker_placement(tmp_path):
    registry = verified_registry(tmp_path)
    scheduler = ResourceScheduler()
    agent = WorkerAgent(
        WorkerAgentConfig("gpu-worker", 1), FixedProbe(), scheduler,
        capability_provider=registry.worker_capabilities,
    )
    agent.heartbeat()
    request = registry.resource_request(
        "render-1", "tenant-1", "native-image", TaskType.TEXT_TO_IMAGE,
    )
    scheduler.submit(request)
    leases = scheduler.schedule(now=10)
    assert len(leases) == 1
    assert leases[0].worker_id == "gpu-worker"
    assert leases[0].vram_mb == 3000
    assert leases[0].ram_mb == 1000
