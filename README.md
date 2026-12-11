# 24K AI CORE

**A modular, license-aware research and runtime foundation for an independent image/video generation system.**

24K AI CORE is a separate project from 24K AI STUDIO. It is designed to host interchangeable generation engines, identity and geometry conditioning, editing, video workflows, quality evaluation, and resource-aware scheduling.

> **Current status:** architecture scaffold and CPU-testable contracts. This repository does not yet contain a trained foundation model, model weights, a GPU inference service, or a production image/video generator. It does not claim to generate images by itself.

## Principles

- No paid API or paid fallback is enabled by default.
- No LoRA training is part of the core design.
- Model code, checkpoints, datasets, and dependencies are reviewed separately for license and provenance.
- Heavy inference must run on a compatible GPU host; Vercel/serverless functions are control-plane infrastructure, not diffusion compute.
- Character identity is canonical and cannot be overwritten by unvalidated generated outputs.
- Face identity, body geometry, pose/motion, scene semantics, and visual quality are separate signals.
- Candidate selection is multi-objective; a single aesthetic score must not override identity or anatomy failures.

## Repository map

- `src/24k_core/contracts.py` — typed task, request, result, model and engine contracts.
- `src/24k_core/registry.py` — engine registry and capability selection.
- `src/24k_core/policy.py` — explicit model/checkpoint/dependency review gate.
- `src/24k_core/runtime.py` — resource checks and safe engine dispatch.
- `src/24k_core/pipeline.py` — staged generation orchestration.
- `src/24k_core/identity/` — protected reference-bank contracts and identity scoring interfaces.
- `src/24k_core/geometry/` — pose/body measurement contracts and confidence-aware validation.
- `src/24k_core/quality/` — multi-objective quality reports and Pareto selection.
- `src/24k_core/engines/mock.py` — deterministic CPU engine for testing contracts only.
- `docs/ARCHITECTURE.md` — system boundaries and data flow.
- `docs/ROADMAP.md` — implementation sequence and measurable exit criteria.
- `docs/MODEL_REVIEW.md` — license and provenance review template.

## Quick start

Python 3.11+:

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows:
# .venv\\Scripts\\activate
pip install -e ".[dev]"
pytest
```

Run the CPU contract demo:

```bash
python examples/mock_generation.py
```

The mock engine returns metadata only. It is not an image generator.

## Current implementation boundary

The scaffold provides enforceable interfaces and tests. Real model adapters (for example SDXL, SANA, FLUX.2 Klein, or a video model) must be added only after the exact checkpoint, VAE, text encoder, identity components, detector weights, and runtime dependencies pass individual license and hardware review. A permissive repository license does not automatically license its model weights or datasets.

## Safety and privacy

Reference images are sensitive user data. The core interfaces avoid logging image bytes or prompts by default. A production deployment must add explicit retention controls, access controls, secure storage, and deletion workflows before accepting private uploads.

## License

Project code: Apache-2.0. Third-party models, weights, datasets, and services retain their own licenses and terms. See `THIRD_PARTY_NOTICES.md`.
