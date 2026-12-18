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
