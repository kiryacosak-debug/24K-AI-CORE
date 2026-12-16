# Verified checkpoint loader

`VerifiedCheckpointLoader` is the trusted loading boundary for the native
24K Flow-DiT baseline. It accepts a local checkpoint path, a trusted model
instance created from reviewed configuration, and an approved `ModelManifest`.

Sequence:
1. Validate manifest license/readiness and declared SHA-256.
2. Open a regular file and enforce a maximum size using its open file descriptor.
3. Stream the file through SHA-256 and compare the digest before deserialization.
4. Deserialize only with PyTorch `weights_only=True`; no unrestricted pickle
   fallback is provided.
5. Accept a raw state dictionary or the model state under the `model` key.
6. Re-hash the same open file descriptor after deserialization to detect changes
   during loading; enforce the byte limit while streaming.
7. Require exact state keys, dense tensor values, exact tensor shapes, and
   finite floating-point values.
8. Load strictly, then attach the verified digest and model identity to the
   in-memory model.

The loader rejects unknown architectures, missing/unexpected keys, malformed
tensors, oversized files, hash mismatches and unapproved manifests. It does not
download weights, execute arbitrary checkpoint code, or silently resize/cast
architecture dimensions. PyTorch may cast compatible source tensor dtypes into
the model's configured parameter dtype during strict loading.

## Important limits

The loader proves that the bytes loaded match the manifest digest and fit the
instantiated model's tensor contract. It does not prove that the weights are
well-trained, safe from backdoors, or actually licensed merely because the
manifest says so. The manifest must come from a trusted review process; do not
construct it from user-supplied metadata. Keep checkpoint files private and
verify provenance before approving a digest.

The loader currently targets native Flow-DiT PyTorch state dictionaries only.
Other architectures and safetensors require their own explicit, reviewed loader.
