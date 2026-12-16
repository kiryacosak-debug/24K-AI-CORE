# Roadmap and exit criteria

## Phase 0 — Repository foundation (implemented scaffold)
- [x] Typed engine/request/result contracts.
- [x] Fail-closed license gate.
- [x] Resource-aware runtime dispatch.
- [x] Protected identity reference-bank interface.
- [x] Confidence-aware geometry comparison.
- [x] Multi-objective Pareto candidate filtering.
- [x] CPU mock and unit tests.
- [ ] Run CI on GitHub Actions and verify on a clean environment.

## Phase 1 — Reproducible research adapters
- [ ] Model manifest with exact checkpoint hashes and component-level license records.
- [ ] Storage abstraction and secure reference upload lifecycle.
- [ ] Real image adapter behind an explicit feature flag.
- [ ] Benchmark memory, latency, output resolution, and failure rate on an actual GPU.
- Exit: repeatable benchmark report, approved licenses, reproducible environment lock.

## Phase 2 — Identity and anatomy validators
- [ ] Compare AuraFace and SFace under a reviewed model-license policy.
- [ ] Face detection/landmarks with a commercially suitable detector.
- [ ] DWPose/MMPose adapter after detector and checkpoint review.
- [ ] Reference-angle selection and confidence-aware scoring.
- [ ] Body proportion and hand-quality evaluators.
- Exit: test set with pose/lighting/crop strata, false-accept/false-reject analysis, hard-failure thresholds.

## Phase 3 — Editing and control
- [ ] Mask/segmentation interfaces.
- [ ] Pose/depth/edge conditioning interfaces.
- [ ] Local repair with protected-region compositing.
- [ ] Pixel-difference tests on protected regions.

## Phase 4 — Video and temporal memory
- [ ] Video engine implementation.
- [ ] Frame sampling and identity drift evaluator.
- [ ] Separate identity, narrative, historical latent, and temporal working memory.
- [ ] Temporal flicker, pose jitter, clothing consistency, and face drift reports.

## Phase 5 — Own model research
- [ ] Select architecture only after GPU and data budget are known.
- [ ] Build provenance-filtered datasets and duplicate detection.
- [ ] Establish baselines before training.
- [ ] Train only when compute, data rights, and budget are sufficient.

## Non-negotiable constraints
- No paid API fallback by default.
- No LoRA training in the project plan.
- No claiming unlimited free GPU.
- No production use of unreviewed weights or datasets.
- No modification of 24K AI STUDIO as a side effect of CORE development.
