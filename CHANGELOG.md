# 24K AI CORE — Change Log

## 2026-12-18
- Added `src/core24k/application.py` in commit `d9f294a7712ee1a75d76ed866d931561cfd46c0a`.
  - Composes the authenticated gateway and existing native worker application.
  - Shares the exact same generation repository, private asset service, profile repository, and cognitive system between gateway and worker.
  - Requires an explicit authenticated tenant context and a verified `NativeModelBundle`; no random weights or remote fallback.
  - Exposes the composed worker, repository, assets, and model bundle on app state for deployment observability.
  - Explicitly documents single-tenant worker context; multi-tenant deployment must isolate workers or use the existing authenticated remote worker transport.
- No tests, CI, or deployment run, per project instruction.
