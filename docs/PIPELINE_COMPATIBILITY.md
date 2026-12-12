# Pipeline compatibility gate

The image pipeline requires a signed-off compatibility declaration
(`PipelineCompatibilitySpec`) before it can be constructed. Matching tensor
shapes are not sufficient.

The gate checks:
- Flow-DiT architecture identifier and revision;
- loaded checkpoint SHA-256 against the approved component manifest;
- exact VAE latent-space identity: family, revision, channels, downsample
  factor, scaling factor, input channels and input range;
- text encoder identity and revision;
- tokenizer identity and revision;
- context dimension and Flow-DiT width, depth, attention heads and patch size.

A mismatch fails closed before sampling. The text encoder's runtime output also
carries its encoder/tokenizer identities and revisions; deployments should
compare these to the compatibility declaration before using cached encodings.

The checksum field must be populated by the trusted checkpoint-loading path
after verifying the artifact. It is not safe to assign a manifest hash to an
unverified in-memory model merely to pass this check. Production should create
the spec from the reviewed registry record, never from user input.

This gate establishes declared component compatibility; it does not prove that
the checkpoint was trained well, that the weights are authentic without a
trusted artifact loader, or that generated images are high quality. It does
not download weights or add hardware.
