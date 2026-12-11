# 24K latent and conditioning contract

## Why this boundary exists

A latent tensor is not interchangeable merely because two VAEs emit the same number
of channels. VAE family, exact revision, downsample factor, latent scaling and input
normalization are part of the tensor's meaning. 24K stores that identity with every
cached sample and rejects mismatches before training or inference.

## Current interfaces

- `LatentAutoencoder`: RGB tensor to scaled latent tensor and back.
- `TextEncoder`: prompt batch to token hidden states plus attention mask.
- `LatentSpec`: immutable VAE-space fingerprint.
- `LatentMetadata`: source, SHA-256, license/rights verification and exact encoder IDs.
- `LatentSample`: latents + text states + mask + provenance.

The Diffusers adapter wraps an already-loaded AutoencoderKL. The Hugging Face adapter
wraps an already-loaded tokenizer/model. Neither downloads weights or chooses a model.

## Important compatibility rules

1. Do not mix SD/SDXL VAE latents with SANA DC-AE latents.
2. Do not assume a repository's code license also licenses its checkpoint, tokenizer,
   text encoder or training data.
3. Cache deterministic VAE posterior modes by default. Posterior sampling is opt-in.
4. Every sample needs verified rights and exact VAE/text-encoder revisions.
5. Text attention masks are retained. The current Flow-DiT baseline does not yet consume
   masks, so a masked cross-attention update is required before padding-sensitive
   production text conditioning is enabled.
6. No pretrained VAE, text encoder, or generator weights are bundled by this commit.

## Candidate profiles (not selected or bundled)

| Profile | Latent channels | Downsample | Scale | Status |
|---|---:|---:|---:|---|
| SDXL AutoencoderKL | 4 | 8 | checkpoint-configured (commonly 0.13025) | Adapter-compatible; exact weights/license must be checked |
| SANA DC-AE | 32 | 32 | 0.41407 in referenced SANA config | Different latent space; separate profile/checkpoint required |

The numbers above are reference configuration values, not permission to redistribute
weights or proof that arbitrary checkpoints are compatible.

## Cache format

Version 1 uses a PyTorch tensor payload saved atomically with `weights_only=True`
loading. Each sample stores tensor shapes, metadata and the complete latent spec.
The cache rejects unsupported versions, missing rights metadata and latent fingerprint
mismatches. Keep caches private when source images or captions are private.
