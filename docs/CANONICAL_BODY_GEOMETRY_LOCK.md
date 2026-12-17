# Canonical Body Geometry Lock

## Purpose

The identity package now includes a deterministic body-geometry profile and evaluator. It gives each approved character identity a versioned set of scale-invariant proportions and compares generated image or video-frame measurements against that profile.

This is a measurement and quality-gating component. It does not modify anatomy, generate pose landmarks, or guarantee that a model follows the profile.

## Data flow

1. An operator approves one or more rights-cleared reference assets for a character.
2. A deployment-provided pose estimator extracts normalized 2D landmarks with confidence values.
3. `measure_body_geometry` derives shoulder/hip width, torso/leg length, and left/right leg symmetry ratios.
4. `build_body_geometry_profile` uses the median across approved references to reduce single-reference noise.
5. The profile is versioned and retains the source reference IDs. Existing profiles are immutable by convention: changes create a new version.
6. Each generated image or video frame is measured by the same configured landmark pipeline.
7. `evaluate_body_geometry` returns per-ratio relative deltas, an aggregate score, and a fail-closed acceptance decision.

## Integration with video temporal gate

A configured `VideoTemporalEvaluator` can run the same landmark extractor on every decoded frame, call `measure_body_geometry`, then compare each result with the selected canonical profile. It should populate `FrameSignal.body_score` with the geometry report score and `FrameSignal.body_ratio_delta` with the maximum relative ratio delta. The existing `TemporalPolicy.max_body_ratio_delta` then rejects drift across the clip.

The evaluator must return exactly one frame signal for every frame. It must not synthesize missing measurements: missing landmarks, low confidence, or an unsupported view should fail closed or be reported as unavailable according to the deployment's explicit policy.

## Important boundaries

- No pose-estimation model is bundled or silently downloaded by this component.
- Landmark coordinate convention, camera perspective, occlusion handling, and confidence calibration belong to the selected pose-estimation adapter.
- The initial profile uses four explicit ratios. It is not a full 3D body model and cannot infer absolute body dimensions from a 2D image.
- A profile is only as reliable as its approved references and landmark extractor.
- The default relative-delta tolerance is a configurable starting value, not a universal biological or visual threshold. Calibrate it on licensed validation data before enabling production rejection.
- Generated outputs never become canonical references automatically; human approval and a new profile version are required.
- The module is framework-free and does not require a model download.

## Public API

- `measure_body_geometry(landmarks)`
- `build_body_geometry_profile(character_id, measurements, source_reference_ids=...)`
- `evaluate_body_geometry(profile, measurement)`
- `evaluate_body_geometry_sequence(profile, measurements)`

All measurements require finite coordinates, confidence values, and the complete required landmark set. Low-confidence and degenerate measurements are rejected.
