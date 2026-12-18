# Native 24K Video Generation and Sequence Training

## Architecture

The native video path composes the shared 24K text encoder and latent autoencoder with the spatiotemporal VideoFlowDiT. Its factorized temporal and spatial attention predicts a joint velocity field over a complete latent clip rather than generating unrelated still frames.

The flow-matching objective supervises both per-frame latent velocity and adjacent-frame velocity differences. This temporal derivative term encourages coherent evolution across time; it is not, by itself, a perceptual motion or flicker guarantee.

## Sequence data contract

`NativeVideoTrainingRecord` and `prepare_native_video_training_batch` require:
- Explicit rights attestation, source, license identifier, consent record, stable record ID, and caption.
- RGB floating frames normalized to [-1,1], with a shared frame count and dimensions per batch.
- Strictly increasing frame timestamps matching the normalized sampling FPS.
- The versioned native byte-BPE tokenizer and the exact model vocabulary/PAD configuration.
- Optional canonical identity conditioning embeddings, per-frame identity embeddings from a supplied evaluator, and frame-aligned pose keypoints. Optional supervision must be consistent across the batch.

The loader checks supplied provenance claims and tensor structure. It does not independently establish copyright ownership, consent validity, identity correctness, or evaluator accuracy. Those remain external governance and data-quality responsibilities.

## Training and identity continuity

`train_native_video_batch` performs a finite-checked optimizer step over the validated sequence batch. It reports mean adjacent-frame cosine similarity only when per-frame identity embeddings are supplied by an explicitly configured evaluator. This is a measured dataset signal, not a generator identity-quality score and not a substitute for independent rendered-video evaluation.

Identity conditioning is provided as a stable reference embedding to the temporal model; pose sequences are frame aligned. A static pose anchor is not treated as motion capture. No identity or pose measurements are fabricated when the relevant evaluator or annotations are absent.

## Checkpoint lifecycle

Video checkpoints are architecture-bound and require:
- Exact tokenizer identity, vocabulary and PAD ID.
- Dataset and preprocessing identifiers, training step count and explicit consent record references.
- Evaluation report identifier and a passed external quality gate.
- Identity and temporal evaluator identifiers.
- An explicit approval record accepted by a trusted deployment-supplied verifier.

Loading uses PyTorch `weights_only=True`, strict state-dictionary loading and exact architecture comparison. Inference remains disabled until the approved checkpoint has loaded successfully. The engine also fails closed when the model is not checkpoint-ready.

## Current limitations

The repository now contains the native architecture, sequence batch contract, flow-training path, checkpoint lifecycle and runtime gate. It does not contain a licensed production-scale video dataset, trained model weights, an approved checkpoint, or independently validated identity/motion evaluators. Therefore this is a buildable training and governance pipeline, not yet a trained or quality-certified text-to-video product. No tests, CI, merge or deployment were run as part of this construction step.


## Runtime acceptance gate

NativeVideoEngine requires a configured per-frame temporal evaluator by default. If no evaluator is configured, inference fails closed before sampling. The evaluator must return exactly one validated FrameSignal per output frame; identity/anatomy thresholds and any available clothing, motion, and geometry signals are applied by the temporal policy. Clips failing a hard gate are rejected and are not written to the private artifact store. Deployments may explicitly disable this requirement only for controlled development workflows, where the absence of temporal certification must remain visible in result metadata.
