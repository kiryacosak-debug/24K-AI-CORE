# 24K AI CORE

**An independent, modular foundation for a native cognitive and multimodal generation application.**

24K AI CORE is separate from 24K AI STUDIO. The repository contains a first-party gateway/UI, cognitive runtime architecture, memory and learning systems, safe-tool contracts, private media storage, identity/profile conditioning, native image/video architectures, job orchestration, worker transport, checkpoint gates, and training/evaluation infrastructure.

> **Current status:** substantial application and cognitive architecture code is present and partially integrated. The repository does not yet evidence a complete production deployment, trained native foundation models, or a live GPU inference service. Model architectures and training scaffolds are not trained models.

## Product scope
- Conversation, cognitive reasoning, memory, retrieval, feedback, calibration, and controlled learning.
- Generate, precision Edit, and Video through native job workers.
- Canonical identity and pose reference contracts.
- Private profiles, private assets, and media gallery.
- Audio ingestion and speech synthesis integration points.
- Safe, explicitly allowlisted tool execution.
- Durable job queues, leases, retries, worker orchestration, and resource dispatch.
- Dataset, checkpoint, evaluation, and model-promotion workflows.

## Key composition points
- `src/core24k/application.py` — composes the authenticated gateway and native worker against the same job repository, profile repository, private asset service, and cognitive runtime. The optional native reference conditioner is passed through to both native media backends.
- `src/core24k/deployment.py`, `src/core24k/providers/environment.py` and `src/core24k/asgi.py` — concrete OIDC/PostgreSQL/S3 control-plane provider and Uvicorn ASGI entrypoint. The control-plane/UI can start before model training; native execution is enabled only with verified checkpoints and tenant worker context. See `docs/DEPLOYMENT_COMPOSITION.md`.
- `src/core24k/gateway/app.py` — authenticated HTTP API, first-party UI, private media routes, cognition routes, and worker lifecycle.
- `src/core24k/jobs/application.py` — composes the long-running native Generate/Edit/Video worker.
- `src/core24k/jobs/native_bundle.py` — strict verified-checkpoint loader for native image, video, and autoencoder components.
- `src/core24k/cognition/system.py` — integrated cognitive runtime entry point with memory, reasoning, feedback, and learning adapters.
- `docs/` and root project-state files — architecture decisions, module status, known issues, and next construction steps.

## Current implementation boundary
- Native image/video inference fails closed unless compatible trained checkpoints and manifests pass integrity and architecture checks.
- Native identity conditioning is an explicit injectable dependency; a trained conditioner is not bundled by default.
- Production auth, database, private object storage, cognitive checkpoints, model bundle, and worker deployment are deployment-owned dependencies.
- The current native worker composition is single-tenant by authenticated context. Multi-tenant deployments must isolate workers or use the existing authenticated remote-worker transport.
- No paid API or paid fallback is enabled by default.
- No remote model fallback or random-weight inference is permitted.

## Development
Python 3.11+.

Optional dependency groups are declared in `pyproject.toml`:
- `api` — FastAPI gateway
- `training` — PyTorch model/training runtime
- `vision` — vision runtime dependencies
- `postgres` — PostgreSQL adapter
- `images` — image and video asset processing
- `audio` — audio preprocessing
- `deployment` — OIDC/JWKS verification, PostgreSQL, S3-compatible private media storage and the production ASGI runtime

The mock engine is metadata-only and is not a real image generator.

## Operational constraints
- Heavy inference requires a compatible GPU host; serverless control-plane hosting is not diffusion compute.
- Model code, checkpoints, datasets, and third-party dependencies require separate license/provenance review.
- Private reference media requires authenticated access, retention controls, and deletion policies.
- Tests, CI, and deployment are intentionally not run during the current construction phase without explicit project-owner approval.

## License
Project source code is MIT. Third-party models, weights, datasets, and services retain their own licenses and terms. See `THIRD_PARTY_NOTICES.md`.
