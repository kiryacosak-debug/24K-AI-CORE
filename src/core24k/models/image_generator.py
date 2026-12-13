"""End-to-end native text and visual-conditioned image generation stack."""
from __future__ import annotations

from typing import Mapping

import torch
from torch import Tensor, nn

from .flow_dit import FlowDiT, sample_flow
from .latent_autoencoder import NativeLatentAutoencoder
from .text_encoder import NativeTextEncoder


class NativeImageGenerator(nn.Module):
    """Owns native text, shared latent autoencoding, and visual-conditioned flow.

    Optional identity, pose, depth, edit, and RGB image branches are tokenized
    inside FlowDiT and cross-attended at every denoising block. Components are
    initialized from scratch; quality requires training on licensed data.
    """

    architecture_id = "24k-native-image-generator"
    architecture_revision = "2"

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
        """Map RGB images normalized to [-1,1] into the native VAE latent space."""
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
    ) -> Tensor:
        """Generate RGB images; visual_inputs may carry identity/pose/depth/edit cues."""
        if type(height) is not int or type(width) is not int or height < 16 or width < 16:
            raise ValueError("height and width must be integers of at least 16")
        if height % 16 or width % 16:
            raise ValueError("height and width must be divisible by 16")
        if type(steps) is not int or steps < 1:
            raise ValueError("steps must be a positive integer")
        parameter = next(self.parameters())
        input_ids = input_ids.to(device=parameter.device, dtype=torch.long)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device=parameter.device, dtype=torch.bool)
        if visual_inputs is not None:
            visual_inputs = {
                name: value.to(device=parameter.device) for name, value in visual_inputs.items()
            }
        text = self.encode_prompts(input_ids, attention_mask)
        latent_height = height // self.autoencoder.spatial_downsample_factor
        latent_width = width // self.autoencoder.spatial_downsample_factor
        latents = sample_flow(
            self.flow, shape=(input_ids.shape[0], self.flow.latent_channels,
                              latent_height, latent_width),
            context=text.context_states, context_mask=text.attention_mask,
            visual_inputs=visual_inputs,
            steps=steps, device=parameter.device, generator=generator,
        )
        return self.decode_latents(latents)
