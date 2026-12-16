# Temporal evaluation and memory

The evaluator consumes measurements produced by upstream, separately licensed visual evaluators. It does not inspect pixels and does not manufacture face, pose, anatomy, clothing, or motion scores.

Per-frame inputs can include identity and anatomy confidence, clothing/accessory continuity, pose delta and landmark jitter, motion smoothness, and body-ratio change against a stable reference.

TemporalPolicy applies hard thresholds. evaluate_timeline returns frame indices and failure categories so rejected clips can be diagnosed before candidate ranking. Thresholds are engineering defaults, not validated perceptual constants; calibrate them against labeled clips.

TemporalMemory stores bounded segment metadata and latent references, not large tensors. Writes require an explicit quality-validator pass. Identity memory remains separate and cannot be overwritten by temporal history.

This is an evaluation contract and memory index, not a face detector, pose estimator, optical-flow model, temporal diffusion model, or trained video generator. Real evaluators and compatible weights remain separate dependencies.
