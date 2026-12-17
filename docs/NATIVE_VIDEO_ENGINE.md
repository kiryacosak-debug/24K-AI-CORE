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
