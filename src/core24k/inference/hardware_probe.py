"""Best-effort local hardware discovery using standard OS interfaces and optional runtimes.

The probe reports measured capacity; it never invents GPU memory or assumes that
a detected accelerator is compatible with every model.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import platform
import shutil
import subprocess
from typing import Protocol


@dataclass(frozen=True)
class GPUDevice:
    index: int
    name: str
    backend: str
    total_memory_mb: int
    free_memory_mb: int

    def __post_init__(self) -> None:
        if self.index < 0 or not self.name.strip():
            raise ValueError("GPU index and name are required")
        if self.backend not in {"cuda", "rocm", "mps"}:
            raise ValueError("unsupported accelerator backend")
        if min(self.total_memory_mb, self.free_memory_mb) < 0:
            raise ValueError("GPU memory cannot be negative")
        if self.free_memory_mb > self.total_memory_mb and self.total_memory_mb > 0:
            raise ValueError("free GPU memory cannot exceed total memory")


@dataclass(frozen=True)
class HardwareSnapshot:
    platform_name: str
    architecture: str
    cpu_name: str
    logical_cpu_count: int
    total_ram_mb: int
    available_ram_mb_value: int
    total_disk_mb: int
    available_disk_mb: int
    gpus: tuple[GPUDevice, ...]

    def __post_init__(self) -> None:
        if self.logical_cpu_count < 1:
            raise ValueError("logical_cpu_count must be positive")
        values = (
            self.total_ram_mb, self.available_ram_mb_value,
            self.total_disk_mb, self.available_disk_mb,
        )
        if min(values) < 0:
            raise ValueError("hardware capacities cannot be negative")
        if self.available_ram_mb_value > self.total_ram_mb:
            raise ValueError("available RAM cannot exceed total RAM")
        if self.available_disk_mb > self.total_disk_mb:
            raise ValueError("available disk cannot exceed total disk")

    def available_vram_mb(self) -> int:
        # Do not sum separate devices: a single-device model must fit on one GPU.
        return max((gpu.free_memory_mb for gpu in self.gpus), default=0)

    def available_ram_mb(self) -> int:
        return self.available_ram_mb_value

    def device_type(self) -> str:
        if any(gpu.backend in {"cuda", "rocm"} for gpu in self.gpus):
            return "cuda"
        if any(gpu.backend == "mps" for gpu in self.gpus):
            return "mps"
        return "cpu"


class HardwareProbe(Protocol):
    def probe(self) -> HardwareSnapshot: ...


class SystemHardwareProbe:
    """Discover host RAM, CPU, disk and visible accelerators without mandatory deps."""

    def __init__(self, *, disk_path: str | Path = "/") -> None:
        self.disk_path = Path(disk_path)

    def probe(self) -> HardwareSnapshot:
        total_ram, available_ram = self._memory_info()
        disk = shutil.disk_usage(self.disk_path)
        return HardwareSnapshot(
            platform_name=platform.platform(),
            architecture=platform.machine() or "unknown",
            cpu_name=self._cpu_name(),
            logical_cpu_count=max(1, os.cpu_count() or 1),
            total_ram_mb=total_ram,
            available_ram_mb_value=min(total_ram, available_ram),
            total_disk_mb=disk.total // (1024 * 1024),
            available_disk_mb=disk.free // (1024 * 1024),
            gpus=self._gpu_devices(),
        )

    @staticmethod
    def _cpu_name() -> str:
        processor = platform.processor().strip()
        if processor:
            return processor
        if platform.system() == "Linux":
            try:
                for line in Path("/proc/cpuinfo").read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines():
                    if line.lower().startswith(("model name", "hardware")):
                        return line.split(":", 1)[-1].strip() or "unknown"
            except OSError:
                pass
        return platform.machine() or "unknown"

    @staticmethod
    def _memory_info() -> tuple[int, int]:
        system = platform.system()
        if system == "Linux":
            values: dict[str, int] = {}
            try:
                for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
                    key, raw = line.split(":", 1)
                    fields = raw.strip().split()
                    if fields and key in {"MemTotal", "MemAvailable", "MemFree"}:
                        values[key] = int(fields[0]) // 1024
                total = values["MemTotal"]
                available = values.get("MemAvailable", values.get("MemFree", 0))
                return total, min(total, available)
            except (OSError, KeyError, ValueError):
                pass
        elif system == "Windows":
            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(MemoryStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return (
                    status.ullTotalPhys // (1024 * 1024),
                    status.ullAvailPhys // (1024 * 1024),
                )
        elif system == "Darwin":
            total_raw = SystemHardwareProbe._command(
                ["sysctl", "-n", "hw.memsize"]
            )
            vm_raw = SystemHardwareProbe._command(["vm_stat"])
            try:
                total = int(total_raw.strip()) // (1024 * 1024)
                page_size = 4096
                first = vm_raw.splitlines()[0]
                if "page size of" in first:
                    page_size = int(first.split("page size of", 1)[1].split("bytes", 1)[0].strip())
                counts: dict[str, int] = {}
                for line in vm_raw.splitlines()[1:]:
                    if ":" in line:
                        key, raw = line.split(":", 1)
                        digits = "".join(ch for ch in raw if ch.isdigit())
                        if digits:
                            counts[key.strip()] = int(digits)
                available_pages = sum(
                    counts.get(key, 0)
                    for key in ("Pages free", "Pages inactive", "Pages speculative")
                )
                return total, min(total, available_pages * page_size // (1024 * 1024))
            except (ValueError, IndexError):
                pass

        # Portable POSIX fallback; available memory is conservative MemFree.
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            total_pages = os.sysconf("SC_PHYS_PAGES")
            free_pages = os.sysconf("SC_AVPHYS_PAGES")
            total = total_pages * page_size // (1024 * 1024)
            available = free_pages * page_size // (1024 * 1024)
            if total > 0:
                return total, min(total, available)
        except (AttributeError, OSError, ValueError):
            pass
        raise RuntimeError("unable to determine physical memory on this platform")

    @staticmethod
    def _command(args: list[str], *, timeout: float = 2.0) -> str:
        try:
            completed = subprocess.run(
                args, check=True, capture_output=True, text=True,
                timeout=timeout, shell=False,
            )
            return completed.stdout
        except (OSError, subprocess.SubprocessError):
            return ""

    @staticmethod
    def _gpu_devices() -> tuple[GPUDevice, ...]:
        devices = SystemHardwareProbe._torch_gpu_devices()
        if devices:
            return devices
        return SystemHardwareProbe._nvidia_smi_devices()

    @staticmethod
    def _torch_gpu_devices() -> tuple[GPUDevice, ...]:
        if importlib.util.find_spec("torch") is None:
            return ()
        try:
            import torch
            found: list[GPUDevice] = []
            if torch.cuda.is_available():
                backend = "rocm" if getattr(torch.version, "hip", None) else "cuda"
                for index in range(torch.cuda.device_count()):
                    properties = torch.cuda.get_device_properties(index)
                    free_bytes, total_bytes = torch.cuda.mem_get_info(index)
                    found.append(GPUDevice(
                        index=index,
                        name=str(properties.name),
                        backend=backend,
                        total_memory_mb=int(total_bytes) // (1024 * 1024),
                        free_memory_mb=int(free_bytes) // (1024 * 1024),
                    ))
            if found:
                return tuple(found)
            mps = getattr(getattr(torch, "backends", None), "mps", None)
            if mps is not None and mps.is_available():
                return (GPUDevice(
                    index=0, name="Apple Metal (unified memory)", backend="mps",
                    total_memory_mb=0, free_memory_mb=0,
                ),)
        except (ImportError, OSError, RuntimeError, AttributeError):
            return ()
        return ()

    @staticmethod
    def _nvidia_smi_devices() -> tuple[GPUDevice, ...]:
        executable = shutil.which("nvidia-smi")
        if executable is None:
            return ()
        output = SystemHardwareProbe._command([
            executable, "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        devices: list[GPUDevice] = []
        for index, line in enumerate(output.splitlines()):
            fields = [part.strip() for part in line.split(",")]
            if len(fields) != 3:
                continue
            try:
                total, free = int(fields[1]), int(fields[2])
                devices.append(GPUDevice(
                    index=index, name=fields[0], backend="cuda",
                    total_memory_mb=total, free_memory_mb=min(total, free),
                ))
            except (ValueError, TypeError):
                continue
        return tuple(devices)
