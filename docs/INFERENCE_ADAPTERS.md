# Inference adapters

The inference runtime is deliberately split into two layers:

- `EngineJobBackend` maps queued Generate/Edit/Video jobs to a verified model
  registered in `VerifiedModelRegistry`.
- Architecture adapters implement the stable `Engine` contract for concrete,
  already-loaded pipelines.

## Flow-DiT image adapter

`FlowDiTImageEngine` wraps `ImageGenerationPipeline` for text-to-image and,
when explicitly configured, image-edit. It requires a compatible loaded
pipeline, a private image asset sink, and (for editing) an authorized reference
resolver that supplies source pixels and an edit mask. The resolver can pass
only source images, edit masks, and declared visual-conditioning inputs.

## Video pipeline adapter

`PipelineVideoEngine` wraps an already-loaded text-to-video or
image-to-video pipeline. It requires a private video asset sink. Image-to-video
also requires an authorized reference resolver that supplies decoded private
reference images; arbitrary pipeline arguments are rejected. Frame count and
FPS are mandatory at the request contract. The adapter returns only an opaque
private asset identifier, never a provider URL.

## Explicit architecture registration

`EngineAdapterFactory` maps a reviewed architecture identifier to a builder.
It does not dynamically import modules, download weights, or guess compatibility.
Unknown architectures fail closed. Builders must return an object implementing
the `Engine` surface and a concrete `ModelInfo`.

## Current boundary

These are adapter contracts, not installed foundation models. No Flow-DiT
checkpoint, compatible pretrained VAE, text encoder, video model weights, or GPU
runtime is bundled by these changes. A deployment must supply compatible
components, verify their manifests and checksums, and connect real private asset
sinks and tenant-authorized reference resolvers before inference can run.

The image adapter intentionally refuses video tasks; the video adapter
intentionally refuses image tasks. This prevents a model's modality and task
capabilities from being inferred from its name or guessed at runtime.
