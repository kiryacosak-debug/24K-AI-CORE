# Native video generation

`core24k.engines.NativeVideoEngine` adapts the native
`NativeVideoGenerator` (shared latent autoencoder, native text encoder and
spatiotemporal Flow-DiT) to the governed engine contract. The deployment must
supply trained compatible weights, tokenizer, full reviewed license manifest,
and tenant-scoped video artifact store.

The adapter currently supports text-to-video only. It tokenizes the prompt,
generates a bounded latent clip, decodes RGB frames, encodes MP4 using the
approved imageio/FFmpeg runtime, hashes the artifact, and stores it under the
authenticated tenant. Frame count, FPS, dimensions, sampling steps and pixel
budget are bounded. The model registry and resource/license gate are mandatory.

The authenticated gateway exposes `POST /v1/generation/video` when an
explicit video registry and runtime manager are injected into `create_app`.
The endpoint does not select a hosted provider or download weights. Image-to-
video conditioning, character identity/pose conditioning across frames, temporal
quality gating, and a production-trained checkpoint remain separate work.
The current native model initializes from scratch; code presence is not trained
video capability. No tests were run during this construction step.

## Character continuity and temporal acceptance

The video Flow-DiT now has distinct learned projections for a canonical face
embedding (512 dimensions) and per-frame pose keypoints (x, y, confidence).
The native generator accepts both inputs independently and the training loss
passes them into the same conditioning path. Architecture revision is now 2;
revision-1 checkpoints are not assumed compatible.

`CharacterVideoConditioning` loads a tenant-authorized canonical face and
pose anchor. A single pose reference is explicitly marked
`repeated_anchor` and repeated across the timeline; it is not misrepresented
as motion capture. Frame-varying pose sequences can be supplied by a future
sequence-capable resolver.

An optional `VideoTemporalEvaluator` can measure each decoded frame and
return identity, anatomy, clothing, landmark-jitter, and motion-smoothness
signals. When configured, the engine requires exactly one measurement per
frame and rejects clips that fail the temporal policy before MP4 storage.
Without a configured evaluator, the output metadata says
`temporal_quality.status = not_configured`; it is not presented as verified.

A separate `pose_sequence_reference_id` accepts a tenant-authorized,
frame-aligned keypoint trajectory through `TenantPoseSequenceLoader`. The
sequence must contain exactly the requested number of frames and finite
`[x, y, confidence]` values. It is mutually exclusive with a single pose
anchor. This enables time-varying motion conditioning without pretending a
single still pose is captured motion.


## Resource and encoding limits

The adapter enforces both a per-frame pixel ceiling and a total frame-pixel
budget before model inference, preventing a valid frame count multiplied by a
valid resolution from creating an unbounded aggregate tensor. MP4 output uses
even frame dimensions for the configured `yuv420p` pixel format, validates the
frame rate, and checks the temporary artifact size while encoding and before
reading it into memory. The default encoded artifact ceiling is 512 MiB and can
be lowered by the deployment constructor. These are source-level guardrails;
they do not establish GPU capacity, codec availability or live video readiness.


### Bounded host-memory encoding

MP4 encoding converts, validates, appends and releases one RGB frame at a time. It no longer materializes both a full-clip float32 CPU copy and a second full-clip uint8 copy. This reduces encoder-side peak host-memory overhead for long/high-resolution clips. It does not reduce the model output tensor or establish production GPU capacity. Validation errors (including non-finite frames and artifact-size limits) remain distinguishable from codec/runtime failures.


## Pose conditioning tensor integrity

Video pose conditioning now requires a strict integer frame count, and both frame-aligned pose sequences and static pose anchors must be floating-point tensors with the expected shapes and finite values. Invalid loader output is rejected before it reaches the video generator. This is a tensor contract, not a motion-quality or trained-checkpoint validation.


## Decoder input integrity

The video preprocessor requires exact integer frame, size, and byte limits, plus a finite positive duration limit. Upload input must be exact `bytes`; malformed metadata and resource settings are rejected before frame sampling. Source-only hardening; no trained video checkpoint or live inference readiness is implied.


## Hard resource ceilings

Video decoding now caps the configured upload at 500 MiB, clip duration at one hour, sampled frames at 128, output frame size at 1024 pixels, and source frame dimensions at a 100-megapixel absolute ceiling (40 megapixels by default). Container metadata and each decoded frame are checked against the configured source-pixel budget before resizing.


### Absolute duration ceiling
The decoder now enforces a ten-minute absolute duration ceiling regardless of caller configuration, in addition to the byte, frame-count, output-size and source-pixel budgets.


## Native engine boundary integrity

The engine enforces absolute ceilings for frame count, per-frame and total pixel budgets, encoded artifact bytes, and inference steps. Tenant IDs are bounded; tokenizer IDs and masks are validated before inference; model output must be a finite tensor with the exact requested shape and normalized RGB values in [0,1] before temporal evaluation and encoding.
