"""End-to-end latent image generation from caller-supplied, already-loaded components.

No model weights are bundled or downloaded. The pipeline only becomes a generator
when a trained FlowDiT, compatible VAE and compatible text encoder are supplied.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from ..encoders.contracts import LatentAutoencoder, TextEncoder


@dataclass(frozen=True)
class ImageGenerationResult:
    images: Any
    latents: Any
    prompts: tuple[str, ...]
    vae_fingerprint: str
    text_encoder_id: str
    text_encoder_revision: str


class ImageGenerationPipeline:
    def __init__(self, model: Any, autoencoder: LatentAutoencoder, text_encoder: TextEncoder) -> None:
        if int(model.latent_channels) != autoencoder.spec.latent_channels:
            raise ValueError("FlowDiT latent_channels does not match the VAE latent space")
        if int(model.context_projection.in_features) != text_encoder.context_dim:
            raise ValueError("FlowDiT context_dim does not match the text encoder")
        self.model = model
        self.autoencoder = autoencoder
        self.text_encoder = text_encoder

    def generate(
        self,
        prompts: Sequence[str],
        *,
        height: int,
        width: int,
        steps: int = 30,
        seed: int = 0,
    ) -> ImageGenerationResult:
        import torch
        from ..models.flow_dit import sample_flow

        if not prompts or any(not isinstance(p, str) or not p.strip() for p in prompts):
            raise ValueError("prompts must contain non-empty strings")
        if steps < 1:
            raise ValueError("steps must be positive")
        spec = self.autoencoder.spec
        patch = int(self.model.patch_size)
        divisor = spec.downsample_factor * patch
        if height <= 0 or width <= 0 or height % divisor or width % divisor:
            raise ValueError(
                f"height and width must be positive multiples of VAE factor × patch size ({divisor})"
            )
        parameter = next(self.model.parameters())
        device = parameter.device
        encoding = self.text_encoder.encode(prompts)
        context = encoding.hidden_states.to(device=device, dtype=parameter.dtype)
        mask = encoding.attention_mask.to(device=device)
        latent_shape = (
            len(prompts), spec.latent_channels,
            height // spec.downsample_factor, width // spec.downsample_factor,
        )
        generator = torch.Generator(device=device).manual_seed(int(seed))
        self.model.eval()
        if hasattr(self.autoencoder, "eval"):
            self.autoencoder.eval()
        with torch.inference_mode():
            latents = sample_flow(
                self.model, shape=latent_shape, context=context, context_mask=mask,
                steps=steps, device=device, generator=generator,
            )
            images = self.autoencoder.decode(latents)
        if images.ndim != 4 or images.shape[0] != len(prompts):
            raise RuntimeError("VAE decoder returned an invalid image batch")
        return ImageGenerationResult(
            images=images, latents=latents, prompts=tuple(prompts),
            vae_fingerprint=spec.fingerprint,
            text_encoder_id=encoding.encoder_id,
            text_encoder_revision=encoding.revision,
        )
