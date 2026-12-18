"""End-to-end native text, visual-conditioned, and masked-edit image generation."""
from __future__ import annotations

from typing import Mapping

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .flow_dit import FlowDiT, sample_flow
from .latent_autoencoder import NativeLatentAutoencoder
from .text_encoder import NativeTextEncoder


class NativeImageGenerator(nn.Module):
    """Owns native text, shared latent autoencoding, and visual-conditioned flow.

    Optional identity, pose, depth, edit, and RGB image branches are tokenized
    inside FlowDiT and cross-attended at every denoising block. Masked editing
    preserves the source outside the requested edit region.
    """

    architecture_id = "24k-native-image-generator"
    architecture_revision = "4"

    def __init__(
        self, *, vocab_size: int, latent_channels: int = 16,
        text_width: int = 512, text_depth: int = 8, text_heads: int = 8,
        context_dim: int = 768, max_sequence_length: int = 512,
        flow_width: int = 512, flow_depth: int = 8, flow_heads: int = 8,
        flow_patch_size: int = 2, vae_base_channels: int = 64,
        pad_token_id: int = 256,
        visual_context_dims: Mapping[str, int] | None = None,
        visual_input_dims: Mapping[str, int] | None = None,
        visual_spatial_patch_size: int = 8,
    ) -> None:
        super().__init__()
        self.text_encoder = NativeTextEncoder(
            vocab_size=vocab_size, width=text_width, depth=text_depth,
            heads=text_heads, context_dim=context_dim,
            max_sequence_length=max_sequence_length, pad_token_id=pad_token_id,
        )
        self.autoencoder = NativeLatentAutoencoder(
            latent_channels=latent_channels, base_channels=vae_base_channels,
        )
        self.generation_ready = False
        self.flow = FlowDiT(
            latent_channels=latent_channels, width=flow_width, depth=flow_depth,
            heads=flow_heads, patch_size=flow_patch_size, context_dim=context_dim,
            visual_context_dims=visual_context_dims,
            visual_input_dims=visual_input_dims,
            visual_spatial_patch_size=visual_spatial_patch_size,
        )

    def encode_prompts(self, input_ids: Tensor, attention_mask: Tensor | None = None):
        return self.text_encoder(input_ids, attention_mask)

    def encode_images(self, images: Tensor) -> Tensor:
        latents, _, _ = self.autoencoder.encode(images, sample=False)
        return latents

    def decode_latents(self, latents: Tensor) -> Tensor:
        return self.autoencoder.decode(latents)

    @torch.no_grad()
    def generate(
        self, input_ids: Tensor, *, attention_mask: Tensor | None = None,
        height: int = 512, width: int = 512, steps: int = 30,
        generator: torch.Generator | None = None,
        visual_inputs: Mapping[str, Tensor] | None = None,
        source_image: Tensor | None = None,
        edit_mask: Tensor | None = None,
    ) -> Tensor:
        """Generate or edit RGB images; edit_mask=1 marks pixels allowed to change."""
        if not self.generation_ready:
            raise RuntimeError("native image generator requires an approved trained checkpoint")
        if type(height) is not int or type(width) is not int or height < 16 or width < 16:
            raise ValueError("height and width must be integers of at least 16")
        if height % 16 or width % 16:
            raise ValueError("height and width must be divisible by 16")
        if type(steps) is not int or steps < 1:
            raise ValueError("steps must be a positive integer")
        if (source_image is None) != (edit_mask is None):
            raise ValueError("source_image and edit_mask must be supplied together")
        parameter = next(self.parameters())
        device = parameter.device
        input_ids = input_ids.to(device=device, dtype=torch.long)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device=device, dtype=torch.bool)
        if visual_inputs is not None:
            visual_inputs = {name: value.to(device=device) for name, value in visual_inputs.items()}
        text = self.encode_prompts(input_ids, attention_mask)
        latent_height = height // self.autoencoder.spatial_downsample_factor
        latent_width = width // self.autoencoder.spatial_downsample_factor
        source_latents = None
        latent_edit_mask = None
        if source_image is not None and edit_mask is not None:
            source_image = source_image.to(device=device, dtype=parameter.dtype)
            if source_image.shape != (input_ids.shape[0], 3, height, width):
                raise ValueError("source_image must match batch and requested RGB dimensions")
            if edit_mask.ndim != 4 or edit_mask.shape[0] != input_ids.shape[0]:
                raise ValueError("edit_mask must have shape [B,1,H,W] or [B,3,H,W]")
            if edit_mask.shape[1] not in (1, 3) or not torch.isfinite(edit_mask).all():
                raise ValueError("edit_mask must be finite with one or three channels")
            if torch.any((edit_mask < 0) | (edit_mask > 1)):
                raise ValueError("edit_mask values must be in [0,1]")
            source_latents = self.encode_images(source_image)
            latent_edit_mask = F.interpolate(
                edit_mask.to(device=device, dtype=parameter.dtype),
                size=(latent_height, latent_width), mode="area",
            )
            if latent_edit_mask.shape[1] == 3:
                latent_edit_mask = latent_edit_mask.mean(dim=1, keepdim=True)
        latents = sample_flow(
            self.flow, shape=(input_ids.shape[0], self.flow.latent_channels,
                              latent_height, latent_width),
            context=text.context_states, context_mask=text.attention_mask,
            visual_inputs=visual_inputs, source_latents=source_latents,
            latent_edit_mask=latent_edit_mask,
            steps=steps, device=device, generator=generator,
        )
        return self.decode_latents(latents)
