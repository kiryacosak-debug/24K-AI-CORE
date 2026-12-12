# Verified model registration

`VerifiedModelRegistry.register_loaded_flow_dit` is the integration boundary
for a native Flow-DiT image model. It checks that the approved manifest,
compatibility declaration, and checkpoint digest agree; invokes the restricted
checkpoint loader; validates the loaded model against the exact VAE latent
specification, text encoder/tokenizer identities and revisions, and Flow-DiT
dimensions; and only then registers the engine adapter.

The ordinary `register` method remains a metadata/artifact checksum gate for
generic engine adapters. It does not deserialize weights. Use
`register_loaded_flow_dit` when registering the native Flow-DiT image stack.

Registration is in-memory only. A deployment still needs durable registry
metadata, trusted manifest approval, private checkpoint storage, real model
weights, a compatible VAE/text encoder, and a GPU inference host. Passing these
software gates does not mean that a trained generator is present or operational.
