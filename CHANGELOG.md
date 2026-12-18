# 24K AI CORE — Change Log

## 2026-12-18
- Added `src/core24k/application.py` (commit `d9f294a7712ee1a75d76ed866d931561cfd46c0a`).
  - Composes the authenticated gateway and native Generate/Edit/Video worker.
  - Shares the same generation repository, private asset service, profile repository, and cognitive system.
  - Requires verified native checkpoints and an authenticated tenant context; no random weights or remote fallback.
  - Documents single-tenant worker scope; multi-tenant deployment must isolate workers or use the authenticated remote-worker transport.
- Threaded the optional `NativeReferenceConditioner` through:
  - `jobs/native_bundle.py` (commit `b9ecc52c9948693f0f1b5d4b448912eae334e3a1`)
  - `jobs/application.py` (commit `a347966f4c91683beb5f8f30cb5c949e38311887`)
  - `application.py` (commit `638724005c7a8e6e545a62fb421b518bc24a7b9f`)
  This makes a real trained face/pose conditioner injectable into both native image and video execution paths. No dummy conditioner or random projection was added.
- Added durable project state documents: `PROJECT_STATE.md`, `MODULE_REGISTRY.md`, `DECISIONS.md`, `KNOWN_ISSUES.md`, `NEXT_STEPS.md`.
- No tests, CI, or deployment run, per project instruction.

- Added `src/core24k/deployment.py` (commit `06b2ee9b2c86151c0e90754c7c4acc3826dc9201`): environment-driven provider loader and validated dependency contract; no embedded secrets/default providers.
- Added `src/core24k/asgi.py` (commit `6dcb16afcb5c7ec2cf2ea5296781838ebd1f572c`): Uvicorn ASGI entrypoint.
- Added `docs/DEPLOYMENT_COMPOSITION.md` (commit `44eedcd044bc3b9ce238bab600b0ef9f59371485`): exact provider requirements, startup command, and fail-closed boundaries.

- Queue contract integration (2026-12-18):
  - `gateway/app.py` rejects queued submissions if neither native nor distributed workers are configured; when the in-process native worker is active, queued requests must target its verified bundle (`model_id=default`).
  - `jobs/native_backend.py` independently rejects unsupported model IDs for both image and video execution.
  - `gateway/ui.html` no longer auto-selects a registry engine ID for the native queue; it keeps `default` selected and explains the separation between queued native-bundle jobs and direct registry-engine execution.
  - Commits: `6a2d6cb9973920871e6884c609f207a9acc9e246`, `9dc09114af1a9ea974c8730f9c072280d486b843`, `92e56959358454d0040840268f4b43ebbd0491f5`.
  - No tests, CI, or deployment run.

- Added `src/core24k/conditioning/native_reference.py` (commit `09953f78baeb29057aab4d2efaa1c4876e286023`), then refined in `1520bcade3dfebfc2afe3ee6183a6aa30b896542` and `0151ecfa02b674ef326d36f948d351a82fc26217`:
  - Trainable native visual token projection for general image, 512-D face identity, and full-body pose keypoints.
  - Tenant-authorized private asset reads and role-specific asset-kind enforcement.
  - Strict checkpoint/manifest/digest/architecture loading through the existing verified checkpoint loader.
  - Requires already-loaded face and pose extractors; no dummy extractors or untrained inference fallback.
- Updated `jobs/native_runtime.py` (commit `3e9fb2053f6cb07ed9c1f7a88cc7f20568b5bdf1`) to enforce the conditioner context dimension matches both native image and video models.
- Updated native reference token bounds to accommodate whole-body keypoint sets (commits `21b92842ef60a58f47bc9d9456c932dffd41e207` and `0151ecfa02b674ef326d36f948d351a82fc26217`).
- No tests, CI, or deployment run.
