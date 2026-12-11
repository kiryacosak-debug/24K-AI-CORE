# Trainable visual branches in Flow-DiT

Flow-DiT now accepts four independently configured visual token streams:
identity, pose, depth and edit. Each stream has its own input projection and
per-block cross-attention. Each attention residual gate starts at zero, so
adding a branch does not perturb the original text-only initialization.
The gates and all projections/attention weights are ordinary trainable
parameters; this is a full-parameter architecture, not a LoRA adapter.

Configure dimensions with `visual_context_dims`, then pass token tensors as
`visual_contexts={name: [batch, tokens, features]}`. Optional boolean masks
use `visual_masks` with shape `[batch, tokens]`; each sample must retain at
least one token. The training loss and Euler sampler forward these inputs.

Important boundary: this is the model-side interface, not a completed visual
preprocessor. Face encoders, pose/depth estimators, mask-to-token encoders and
their licenses/weights must be selected and integrated separately. The new
branches are randomly initialized and must be trained before they can control
generation. The model still needs compatible VAE/text encoder weights and
substantial GPU training.
