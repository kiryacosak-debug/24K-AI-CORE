# Native checkpoint manifest signing

The native image, video and autoencoder loader already verifies checkpoint
SHA-256, architecture identity/revision, exact model configuration and strict
tensor-only state dictionaries. It also supports Ed25519 manifest signatures.

## Training-side signing

After training and writing the checkpoint file:

1. Compute the checkpoint SHA-256 and place it in the manifest's `sha256` field.
2. Include architecture ID/revision, training steps and exact constructor config.
3. Sign the manifest using `sign_checkpoint_manifest(manifest, private_key=...)`.
4. Serialize the returned object as UTF-8 JSON. Keep the 32-byte Ed25519 private key outside the repository and outside runtime containers.

The signature covers canonical JSON with sorted keys and compact separators,
including `signature_algorithm: "ed25519"`, excluding only the `signature`
field itself.

## Runtime verification

Pass the trusted 32-byte raw Ed25519 public key as
`manifest_public_key` to `load_native_model_bundle`. The loader requires a
valid signature on all three manifests (image, video and autoencoder). A
signed manifest without a configured trusted key is rejected rather than
silently treated as unsigned. When no public key is configured, unsigned
manifests remain available for local development; production deployment should
always configure the trusted key.

Signature verification supplements, rather than replaces, checkpoint digest,
architecture, config, tokenizer and provenance checks. No checkpoint weights,
signing keys or training artifacts are included by this source change.
\nThe loaded checkpoint object exposes `manifest_signature_verified`. Gateway readiness is true only when the image, video and autoencoder components all carry a verified signature from the configured trusted key; the UI reports this separately from checkpoint availability.\n\n`CoreDeploymentDependencies.require_signed_checkpoint_manifests=True` is the production startup gate. It refuses to compose the native worker unless all three loaded components report a verified manifest signature. The deployment provider must load the bundle with the trusted public key first, then enable this gate.\n