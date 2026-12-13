"""Unified native image/video generation and cognitive perception."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Mapping
import torch
from torch import Tensor, nn
from .cognitive_core import CognitiveOutput, NativeCognitiveCore
from .image_generator import NativeImageGenerator
from .video_generator import NativeVideoGenerator

@dataclass(frozen=True)
class GenerationUnderstandingOutput:
    generated: Tensor
    cognition: CognitiveOutput

class NativeMultimodalSystem(nn.Module):
    """One shared text/latent generation space with a cognitive perception loop."""
    architecture_id = "24k-native-multimodal-system"
    architecture_revision = "1"

    def __init__(self, *, vocab_size: int, latent_channels: int = 16,
                 context_dim: int = 256, text_width: int = 256,
                 text_depth: int = 4, text_heads: int = 8,
                 image_width: int = 256, image_depth: int = 4, image_heads: int = 8,
                 video_width: int = 256, video_depth: int = 4, video_heads: int = 8,
                 cognitive_depth: int = 4, cognitive_heads: int = 8,
                 num_actions: int = 16, max_sequence_length: int = 512,
                 vae_base_channels: int = 32, pad_token_id: int = 256,
                 visual_context_dims: Mapping[str, int] | None = None,
                 visual_input_dims: Mapping[str, int] | None = None) -> None:
        super().__init__()
        if context_dim % cognitive_heads:
            raise ValueError("context_dim must be divisible by cognitive_heads")
        self.image_generator = NativeImageGenerator(
            vocab_size=vocab_size, latent_channels=latent_channels,
            text_width=text_width, text_depth=text_depth, text_heads=text_heads,
            context_dim=context_dim, max_sequence_length=max_sequence_length,
            flow_width=image_width, flow_depth=image_depth, flow_heads=image_heads,
            vae_base_channels=vae_base_channels, pad_token_id=pad_token_id,
            visual_context_dims=visual_context_dims, visual_input_dims=visual_input_dims)
        self.video_generator = NativeVideoGenerator(
            vocab_size=vocab_size, latent_channels=latent_channels,
            text_width=text_width, text_depth=text_depth, text_heads=text_heads,
            context_dim=context_dim, max_sequence_length=max_sequence_length,
            video_width=video_width, video_depth=video_depth, video_heads=video_heads,
            vae_base_channels=vae_base_channels, pad_token_id=pad_token_id)
        # Shared module identity: image and video cannot drift into separate latent spaces.
        self.video_generator.text_encoder = self.image_generator.text_encoder
        self.video_generator.autoencoder = self.image_generator.autoencoder
        self.cognitive_core = NativeCognitiveCore(
            vocab_size=vocab_size, width=context_dim, depth=cognitive_depth,
            heads=cognitive_heads, max_sequence_length=max_sequence_length,
            num_actions=num_actions, pad_token_id=pad_token_id,
            visual_input_dims=visual_input_dims)

    @property
    def text_encoder(self): return self.image_generator.text_encoder

    @property
    def autoencoder(self): return self.image_generator.autoencoder

    def understand_image(self, input_ids: Tensor, image: Tensor, *,
                         attention_mask: Tensor | None = None,
                         visual_inputs: Mapping[str, Tensor] | None = None) -> CognitiveOutput:
        return self.cognitive_core(input_ids, attention_mask=attention_mask,
                                   visual_inputs=visual_inputs, images=image)

    def understand_video(self, input_ids: Tensor, video: Tensor, *,
                         attention_mask: Tensor | None = None,
                         visual_inputs: Mapping[str, Tensor] | None = None) -> CognitiveOutput:
        if video.ndim != 5 or video.shape[2] != 3:
            raise ValueError("video must have shape [B,T,3,H,W]")
        return self.cognitive_core(input_ids, attention_mask=attention_mask,
                                   visual_inputs=visual_inputs,
                                   video_clips=video.permute(0,2,1,3,4).contiguous())

    @torch.no_grad()
    def generate_and_understand_image(self, input_ids: Tensor, *,
            attention_mask: Tensor | None = None,
            visual_inputs: Mapping[str, Tensor] | None = None,
            height: int = 256, width: int = 256, steps: int = 8,
            generator: torch.Generator | None = None) -> GenerationUnderstandingOutput:
        rgb = self.image_generator.generate(input_ids, attention_mask=attention_mask,
            visual_inputs=visual_inputs, height=height, width=width, steps=steps,
            generator=generator)
        perceived = ((rgb.float() + 1) * 0.5).clamp(0,1)
        return GenerationUnderstandingOutput(rgb, self.understand_image(
            input_ids, perceived, attention_mask=attention_mask, visual_inputs=visual_inputs))

    @torch.no_grad()
    def generate_and_understand_video(self, input_ids: Tensor, *,
            attention_mask: Tensor | None = None, frames: int = 8,
            height: int = 128, width: int = 128, steps: int = 8,
            generator: torch.Generator | None = None) -> GenerationUnderstandingOutput:
        clip = self.video_generator.generate(input_ids, attention_mask=attention_mask,
            frames=frames, height=height, width=width, steps=steps, generator=generator)
        perceived = ((clip.float() + 1) * 0.5).clamp(0,1)
        return GenerationUnderstandingOutput(clip, self.understand_video(
            input_ids, perceived, attention_mask=attention_mask))
