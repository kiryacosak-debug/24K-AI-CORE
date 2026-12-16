# Local Hardware Discovery

`SystemHardwareProbe` reports CPU identity/count, physical and available RAM,
disk capacity, and visible accelerator devices. Linux, Windows and macOS have
platform-specific RAM probes; optional PyTorch exposes CUDA/ROCm/MPS devices,
with an `nvidia-smi` fallback for NVIDIA systems without PyTorch.

The snapshot implements CORE's existing `ResourceProbe` shape:
`available_ram_mb()`, `available_vram_mb()`, and `device_type()`.

Important safety properties:
- VRAM is the largest single visible GPU's free memory, never the sum of cards.
- Apple MPS is reported as MPS, not mislabelled CUDA; unified-memory availability
  is not fabricated as dedicated VRAM.
- A missing GPU is reported as zero VRAM and CPU device.
- The probe is observational only. It does not allocate memory, reserve a device,
  benchmark throughput, or prove that a particular model fits.
- Detection results are snapshots and must be refreshed before scheduling jobs.
