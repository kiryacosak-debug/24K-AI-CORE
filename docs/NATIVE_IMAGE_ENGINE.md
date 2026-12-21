# Native image generation and character conditioning

## Native Flow-DiT engine

`core24k.engines.NativeFlowImageEngine` adapts the compatibility-checked
`ImageGenerationPipeline` to the governed model registry/runtime contract.
The deployment supplies the already-loaded Flow-DiT, compatible VAE and text
encoder, the complete reviewed model/weights/dependency license manifest, a
tenant-scoped artifact store, and (when references are enabled) a conditioning
resolver. Nothing downloads weights or silently chooses another provider.

The engine validates task, dimensions, pixel budget and sampling-step budget,
runs the native pipeline, checks the decoded tensor for finite RGB pixels,
encodes PNG, computes SHA-256, and writes the artifact through the tenant-scoped
store. The returned artifact URI is therefore a storage reference, not a local
filesystem path.

`RuntimeManager` performs the existing license and resource checks before
execution and forwards the authenticated tenant scope. The gateway exposes
`POST /v1/generation/image` only when both an explicit `ModelRegistry` and
`RuntimeManager` are injected into `create_app`. The client must select a
registered model; there is no automatic paid or unreviewed fallback.

## Independent face and pose references

`CharacterReferenceConditioning` maps the explicit
`face_reference_id` and `pose_reference_id` to different model branches.
Face references must exist in the immutable canonical identity bank. The
tenant reference loader is responsible for ownership checks and returns
provenance and a rights-verification result. Face embeddings are produced by
the configured AuraFace adapter; pose keypoints by the configured whole-body
pose adapter. The two tensors are passed separately to Flow-DiT visual inputs.

A generated image cannot silently replace a canonical identity reference.
Reference promotion remains a separately approved, versioned operation.

## Current boundary

This is an executable adapter path, not a claim that a trained generator is
already available. The image pipeline still requires a trained, compatible
Flow-DiT checkpoint, VAE and text encoder; identity/pose ONNX weights must be
locally supplied, checksum-verified and rights-cleared. The deployment must
implement tenant-aware reference and artifact stores and register only models
whose code, weights and dependencies have been reviewed. No tests were run
during this construction step.


## Output integrity gate

The native image adapter now requires an actual tensor with the exact
`[1, 3, requested_height, requested_width]` shape and finite values before
geometry evaluation, PNG encoding or private artifact storage. A malformed
batch, wrong spatial resolution or NaN/Inf output is rejected before an
artifact can be persisted. This is a source-level output contract; it does not
replace trained model weights or live worker acceptance.


## Artifact size and request-boundary checks

The image adapter validates integer dimensions and applies a configurable PNG
artifact ceiling (128 MiB by default) before the encoded bytes are handed to
private storage. The limit is checked against the in-memory PNG buffer without
creating an additional copy. Pixel and inference-step ceilings remain enforced
independently. These source-level limits do not imply trained checkpoint or
live inference readiness.
## Bounded-memory PNG conversion

PNG preparation now normalizes, clamps, scales and rounds the CPU float32 image buffer in place, then performs one RGB uint8 conversion before encoding. This avoids additional full-size float intermediates during image export. The generated tensor and encoded artifact still consume memory, and the change does not establish trained-checkpoint or live inference readiness.


## Conditioning tensor integrity

The image pipeline now rejects non-finite floating-point values in visual context tokens, visual masks and visual input tensors before inference. It also enforces exact integer types for sampling steps, seed and requested dimensions at the pipeline boundary, including direct callers that bypass the gateway adapter. This is input validation only; it does not certify the semantic quality of supplied conditioning or replace runtime acceptance.


## Reference extractor integrity

Canonical image-reference loading now validates the reference ID, non-empty byte payload, explicit rights-verification boolean and provenance before extraction. Face embeddings and pose keypoints must be floating-point tensors with the exact expected batch/feature shapes and finite values before they enter the visual-conditioning branches. This does not independently verify the truth of rights claims or the accuracy of the extractor models.
