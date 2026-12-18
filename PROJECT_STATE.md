# 24K AI CORE — Project State

Last updated: 2026-12-18
Branch: `build/multimodal-media-ingestion`
Latest recorded commit: `d9f294a7712ee1a75d76ed866d931561cfd46c0a`

## Mission and hard boundaries
- Build the complete independent 24K AI CORE application, not only the cognitive kernel.
- CORE remains separate from 24K AI STUDIO. Never edit Studio from this project.
- No mandatory paid APIs and no paid/remote fallback.
- Preserve the existing black/gold gateway UI; improve code and wiring without redesign.
- Do not run tests, CI, merge, or deploy until the user explicitly approves.
- Never describe architecture-only modules as trained or operational models.

## Current reality
The repository contains substantial cognitive, storage, identity, media, editing, video, job, worker, evaluation, and gateway code. The native application now has an explicit composition root in `src/core24k/application.py` which binds the gateway and native worker to the same job repository and private asset service. The worker remains fail-closed: it requires a verified `NativeModelBundle`, authenticated tenant context, and the cognitive runtime.

This is source-level integration only. No tests were run for this change. No model training, deployment, or live inference was performed.

## Progress bars — definition
1. **Software application construction** is complete only when all user-facing flows (conversation, memory/search, safe tools, Generate, Edit, Video, audio, private gallery, persistence, orchestration, worker execution, and failure/status reporting) are wired end-to-end through the application composition and their runtime dependencies are accounted for.
2. **Cognitive architecture integration** is complete only when the cognition modules are connected into one runtime and their memory, retrieval, reasoning, feedback, calibration, and controlled-learning paths have explicit persistence and execution wiring.
3. Trained weights, datasets, model quality, and production deployment are separate from the first two bars and are not counted as complete merely because model classes or training scaffolds exist.

Do not assign a new percentage unless the corresponding module registry has been reconciled against source code and dependency wiring. Percentages are estimates, not test results.

## Latest implementation
- `src/core24k/application.py`: new unified single-tenant native app composition root. It builds the existing native worker application and passes that worker plus the same job repository, profile repository, private asset service, and cognitive system into the gateway. Verified model checkpoints are required by the existing bundle contract.
- Earlier edits to private precision Edit connect the source image and binary mask loader, enforce tenant/profile ownership and provenance, and composite protected source pixels back after decode.
- UI already exposes Generate/Edit/Video, cognition/audio surfaces, jobs, and a private media gallery. The gallery reads private asset records and job result references.
- The gateway already starts an injected native worker in its lifespan and exposes health capability reporting.

## Current blockers to the first two bars
- No deployment-owned factory/configuration yet supplies real auth verifier, cognitive runtime, database connections, model bundle, storage service, and any required identity/vision extractors as one runnable installation.
- Native image/video inference cannot start until compatible verified checkpoints exist; this is a model-readiness blocker for operational functionality, not a missing Python composition contract.
- Native worker's built-in identity reference conditioner is not supplied by the bundle builder; trained identity/pose encoders and their runtime adapter are still absent.
- Confirm the complete cognitive system construction and durable retrieval/index path; do not assume the presence of individual modules means the whole cognitive stack is assembled.
- Confirm UI job model selection and native queue payload compatibility against the native worker's accepted payload contract.
- Confirm speech/audio inference and private asset ingestion paths are correctly registered in one deployment.

## Session protocol
At the start of every work session:
1. Read this file, `MODULE_REGISTRY.md`, `DECISIONS.md`, `KNOWN_ISSUES.md`, `NEXT_STEPS.md`, and the recent Git history.
2. Inspect current source before editing; do not trust a prior chat summary as proof.
3. Work only on the next item in `NEXT_STEPS.md`; avoid rebuilding existing modules.
4. After each implementation, update `CHANGELOG.md`, the affected registry entries, and this state file.
5. Never run tests/CI or deploy without explicit user approval.
