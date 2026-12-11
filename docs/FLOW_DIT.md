# 24K Native Flow-DiT v0

This is the first native trainable denoiser backbone in 24K AI CORE. It is an implementation baseline informed by the Flow Matching and DiT mechanisms studied during research; it is not a pretrained foundation model and does not imply parity with SANA, Lumina, or FLUX.

## Tensor contract

- Input latent: `[B, C, H, W]`
- Continuous flow time: scalar or `[B]`, in `[0,1]`
- Optional text context: `[B, L, context_dim]`
- Output: predicted velocity with the same shape as the latent input
- Latent H and W must be divisible by patch size.

## Training objective

Sample clean latent `x0`, Gaussian noise `e`, and time `t`:

```text
xt       = (1 - t) * x0 + t * e
v_target = e - x0
loss     = mean((v_model(xt, t, context) - v_target)^2)
```

The baseline uses patch embedding, 2D sinusoidal positions, timestep-adaptive modulation, self-attention, optional text cross-attention, and a zero-initialized velocity head. The zero output initialization gives a stable starting point but means the untrained model initially predicts zero velocity.

## Sampling

`sample_flow` starts with Gaussian latent noise at `t=1` and uses explicit Euler integration toward `t=0`. It is a correctness-first sampler, not an optimized high-order solver.

## What is still required for actual images

1. A licensed and trained text encoder that emits the declared context dimension.
2. A licensed and trained VAE/latent decoder compatible with the latent channel count and scale.
3. A documented, rights-cleared image-caption dataset and preprocessing pipeline.
4. Substantial GPU compute for pretraining; CPU/mobile execution is not a practical substitute.
5. Validation against held-out prompts, identity, anatomy, text rendering, composition, and image-quality benchmarks.

No pretrained weights are included. No external API is called. No LoRA adapter or LoRA training is used.
