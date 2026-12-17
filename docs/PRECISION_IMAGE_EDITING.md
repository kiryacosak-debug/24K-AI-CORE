# Precision image editing

`PrecisionEditConditioning` connects the existing mask-aware image pipeline
to tenant-owned source images and edit masks. The request supplies two distinct
reference IDs: source image first, binary edit mask second. The deployment's
`TenantEditAssetLoader` must authorize both references for the authenticated
tenant, decode them within strict size limits, and return RGB floating-point
pixels and a binary mask.

Mask semantics are fixed throughout the stack:
- `1` means editable;
- `0` means protected.

The native image pipeline encodes the source into VAE latents, downsamples the
mask to latent resolution for denoising, then composites original source pixels
back over every protected pixel after decoding. This final pixel composite
preserves protected pixels exactly; it does not rely on the model to reproduce
them. The source tensor range must match the configured VAE input range.

The authenticated gateway accepts `task: "image_edit"` at
`POST /v1/generation/image`, with `source_image_reference_id` and
`edit_mask_reference_id`. Text-to-image requests cannot smuggle edit assets,
and edit requests cannot omit either reference. Optional face and pose
references continue to travel through their independent conditioning branches.

The loader, image decoder, mask authoring UI, and persistent asset store are
deployment responsibilities. No automatic external image upload or paid
fallback is enabled. No tests were run during this construction step.
