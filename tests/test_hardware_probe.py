from core24k.inference.hardware_probe import (
    GPUDevice,
    HardwareSnapshot,
    SystemHardwareProbe,
)


def test_snapshot_uses_largest_single_gpu_not_sum_of_cards():
    snapshot = HardwareSnapshot(
        platform_name="test", architecture="x86_64", cpu_name="test cpu",
        logical_cpu_count=8, total_ram_mb=32000, available_ram_mb_value=16000,
        total_disk_mb=100000, available_disk_mb=50000,
        gpus=(
            GPUDevice(0, "GPU A", "cuda", 12000, 7000),
            GPUDevice(1, "GPU B", "cuda", 12000, 6000),
        ),
    )
    assert snapshot.available_vram_mb() == 7000
    assert snapshot.available_ram_mb() == 16000
    assert snapshot.device_type() == "cuda"


def test_cpu_only_snapshot_reports_no_fake_vram():
    snapshot = HardwareSnapshot(
        platform_name="test", architecture="arm64", cpu_name="test cpu",
        logical_cpu_count=4, total_ram_mb=8192, available_ram_mb_value=4096,
        total_disk_mb=10000, available_disk_mb=2000, gpus=(),
    )
    assert snapshot.available_vram_mb() == 0
    assert snapshot.device_type() == "cpu"


def test_mps_is_reported_as_mps_not_cuda():
    snapshot = HardwareSnapshot(
        platform_name="macOS", architecture="arm64", cpu_name="Apple",
        logical_cpu_count=10, total_ram_mb=16384, available_ram_mb_value=8192,
        total_disk_mb=100000, available_disk_mb=50000,
        gpus=(GPUDevice(0, "Apple Metal", "mps", 0, 0),),
    )
    assert snapshot.device_type() == "mps"
    assert snapshot.available_vram_mb() == 0


def test_rejects_impossible_memory_values():
    import pytest
    with pytest.raises(ValueError, match="cannot exceed"):
        HardwareSnapshot(
            platform_name="test", architecture="x86", cpu_name="cpu",
            logical_cpu_count=1, total_ram_mb=1024, available_ram_mb_value=2048,
            total_disk_mb=10, available_disk_mb=5, gpus=(),
        )


def test_nvidia_smi_parser_ignores_malformed_rows(monkeypatch):
    monkeypatch.setattr(
        "core24k.inference.hardware_probe.shutil.which",
        lambda name: "/usr/bin/nvidia-smi",
    )
    monkeypatch.setattr(
        SystemHardwareProbe, "_command",
        staticmethod(lambda args, timeout=2.0: (
            "NVIDIA RTX, 16384, 8192\nmalformed\nNVIDIA A, bad, 20\n"
        )),
    )
    devices = SystemHardwareProbe._nvidia_smi_devices()
    assert len(devices) == 1
    assert devices[0].name == "NVIDIA RTX"
    assert devices[0].free_memory_mb == 8192
