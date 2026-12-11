# 24K AI CORE

**A modular, license-aware research and runtime foundation for an independent image/video generation system.**

24K AI CORE is separate from 24K AI STUDIO. It provides interchangeable engine contracts, identity and geometry conditioning interfaces, editing/video task contracts, quality evaluation, and resource-aware scheduling.

> **Current status:** architecture scaffold with CPU-testable contracts. This repository does not yet contain a trained foundation model, model weights, a GPU inference service, or a production image/video generator.

## Principles
- No paid API or paid fallback is enabled by default.
- No LoRA training is part of the core design.
- Review code, checkpoints, datasets, and dependencies separately.
- Heavy inference requires a compatible GPU host; Vercel/serverless is control-plane infrastructure, not diffusion compute.
- Canonical character identity cannot be overwritten by unvalidated outputs.
- Face identity, body geometry, pose/motion, scene semantics, and visual quality remain separate signals.
- Hard identity/anatomy failures cannot be hidden by averaging quality scores.

## Repository map
- `src/core24k/contracts.py` — typed task, request, result, model and engine contracts.
- `src/core24k/registry.py` — engine registry and capability selection.
- `src/core24k/policy.py` — explicit model/checkpoint/dependency review gate.
- `src/core24k/runtime.py` — resource checks and safe engine dispatch.
- `src/core24k/pipeline.py` — staged generation orchestration.
- `src/core24k/identity/` — protected reference-bank contracts.
- `src/core24k/geometry/` — pose/body measurement and validation.
- `src/core24k/quality/` — multi-objective quality reports and Pareto selection.
- `src/core24k/engines/mock.py` — deterministic CPU contract-test engine only.
- `docs/` — architecture, roadmap, and model-review policy.

## Quick start
Python 3.11+:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
python examples/mock_generation.py
```
On Windows activate with `.venv\\Scripts\\activate`.

The mock engine returns metadata only. It is not an image generator.

## Implementation boundary
Real model adapters (SDXL, SANA, FLUX.2 Klein, or a video model) must be added only after the exact checkpoint, VAE, text encoder, identity components, detector weights, and runtime dependencies pass individual license and hardware review. A permissive repository license does not automatically license model weights or datasets.

## Privacy
Reference images are sensitive user data. A production deployment must add explicit retention controls, access controls, secure storage, and deletion workflows before accepting private uploads.

## License
Project source code is MIT. Third-party models, weights, datasets, and services retain their own licenses and terms. See `THIRD_PARTY_NOTICES.md`.
