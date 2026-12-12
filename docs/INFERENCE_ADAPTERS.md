# Inference adapters

The inference runtime is deliberately split into two layers:

- `EngineJobBackend` maps queued Generate/Edit/Video jobs to a verified model
  registered in `VerifiedModelRegistry`.
- Architecture adapters implement the stable `Engine` contract for a concrete
  already-loaded pipeline.

## Flow-DiT image adapter

`FlowDiTImageEngine` wraps `ImageGenerationPipeline` for text-to-image and,
when explicitly configured, image-edit. It requires:

1. a `ModelInfo` with image modality and only supported image tasks;
2. a compatible, already-loaded pipeline;
3. a private asset sink that stores the generated tensor and returns an opaque
   private asset identifier;
4. for editing, an authorized reference resolver that supplies source pixels
   and an edit mask, plus optional precomputed visual conditioning.

The resolver is not allowed to pass arbitrary pipeline arguments. The adapter
accepts only source images, edit masks, and the declared visual conditioning
branches. The image pipeline itself preserves source pixels outside the edit
mask.

## Explicit architecture registration

`EngineAdapterFactory` maps a reviewed architecture identifier to a builder.
It does not dynamically import modules, download weights, or guess compatibility.
Unknown architectures fail closed. Builders must return an object implementing
the `Engine` surface and a concrete `ModelInfo`.

## Current boundary

This is adapter infrastructure, not an installed foundation model. No Flow-DiT
checkpoint, compatible pretrained VAE, text encoder, identity encoder, or GPU
runtime is bundled by this change. A deployment must provide compatible
components, verify their manifests and checksums, and connect a real private
asset sink and tenant-authorized reference resolver before inference can run.

Video remains routed by the model-neutral runtime contract, but requires its
own architecture-specific video pipeline adapter and temporal asset writer.
The image adapter intentionally refuses video tasks.
