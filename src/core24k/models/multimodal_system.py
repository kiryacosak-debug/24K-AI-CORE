"""Unified native image/video generation, perception, and learned refinement."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Mapping
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from .cognitive_core import CognitiveOutput, NativeCognitiveCore
from .image_generator import NativeImageGenerator
from .video_generator import NativeVideoGenerator

@dataclass(frozen=True)
class GenerationUnderstandingOutput:
    generated: Tensor
    cognition: CognitiveOutput

@dataclass(frozen=True)
class RefinementOutput:
    generated: Tensor
    initial: Tensor
    correction_magnitude: Tensor
    iterations: int

class NativeGenerationFeedback(nn.Module):
    """Predicts a trainable latent-space correction from prompt and perceived result."""
    architecture_id = "24k-native-generation-feedback"
    architecture_revision = "1"

    def __init__(self, width: int, latent_channels: int) -> None:
        super().__init__()
        if width <= 0 or latent_channels <= 0:
            raise ValueError("feedback dimensions must be positive")
        hidden = max(width, latent_channels * 4)
        self.norm = nn.LayerNorm(width * 2)
        self.correction = nn.Sequential(
            nn.Linear(width * 2, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, latent_channels + 1),
        )
        # A newly initialized CORE starts by preserving its first candidate.
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)
        self.latent_channels = latent_channels

    def forward(self, text_state: Tensor, perceived_state: Tensor) -> tuple[Tensor, Tensor]:
        if text_state.ndim != 2 or perceived_state.shape != text_state.shape:
            raise ValueError("text and perceived states must share [batch,width]")
        prediction = self.correction(self.norm(torch.cat((text_state, perceived_state), dim=-1)))
        delta = prediction[:, :self.latent_channels]
        gate = torch.sigmoid(prediction[:, self.latent_channels:])
        return delta, gate

class NativeMultimodalSystem(nn.Module):
    """One shared text/latent space with perception-guided native refinement."""
    architecture_id = "24k-native-multimodal-system"
    architecture_revision = "2"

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
        # Exact shared module identity keeps both generators in one learned space.
        self.video_generator.text_encoder = self.image_generator.text_encoder
        self.video_generator.autoencoder = self.image_generator.autoencoder
        self.cognitive_core = NativeCognitiveCore(
            vocab_size=vocab_size, width=context_dim, depth=cognitive_depth,
            heads=cognitive_heads, max_sequence_length=max_sequence_length,
            num_actions=num_actions, pad_token_id=pad_token_id,
            visual_input_dims=visual_input_dims)
        self.generation_feedback = NativeGenerationFeedback(context_dim, latent_channels)

    @property
    def text_encoder(self): return self.image_generator.text_encoder

    @property
    def autoencoder(self): return self.image_generator.autoencoder

    def _text_state(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        encoded = self.text_encoder(input_ids, attention_mask)
        mask = encoded.attention_mask.to(encoded.context_states.dtype).unsqueeze(-1)
        return (encoded.context_states * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)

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
    def refine_image(self, input_ids: Tensor, *, attention_mask: Tensor | None = None,
            visual_inputs: Mapping[str, Tensor] | None = None,
            height: int = 256, width: int = 256, steps: int = 8,
            iterations: int = 2, correction_scale: float = 1.0,
            generator: torch.Generator | None = None) -> RefinementOutput:
        if type(iterations) is not int or iterations < 0:
            raise ValueError("iterations must be a non-negative integer")
        if not 0.0 <= correction_scale <= 2.0:
            raise ValueError("correction_scale must be in [0,2]")
        initial = self.image_generator.generate(input_ids, attention_mask=attention_mask,
            visual_inputs=visual_inputs, height=height, width=width, steps=steps,
            generator=generator)
        current = initial
        text_state = self._text_state(input_ids, attention_mask)
        magnitude = current.new_zeros(())
        for _ in range(iterations):
            latent = self.image_generator.encode_images(current)
            perceived = ((current.float() + 1) * 0.5).clamp(0,1)
            visual_state = self.cognitive_core.vision_encoder(perceived).pooled
            delta, gate = self.generation_feedback(text_state, visual_state)
            applied = delta * gate * correction_scale
            latent = latent + applied.to(latent.dtype)[:, :, None, None]
            current = self.image_generator.decode_latents(latent)
            magnitude = applied.float().norm(dim=-1).mean()
        return RefinementOutput(current, initial, magnitude, iterations)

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

    @torch.no_grad()
    def refine_video(self, input_ids: Tensor, *, attention_mask: Tensor | None = None,
            frames: int = 8, height: int = 128, width: int = 128,
            steps: int = 8, iterations: int = 2, correction_scale: float = 1.0,
            generator: torch.Generator | None = None) -> RefinementOutput:
        if type(iterations) is not int or iterations < 0:
            raise ValueError("iterations must be a non-negative integer")
        if not 0.0 <= correction_scale <= 2.0:
            raise ValueError("correction_scale must be in [0,2]")
        initial = self.video_generator.generate(input_ids, attention_mask=attention_mask,
            frames=frames, height=height, width=width, steps=steps, generator=generator)
        current = initial
        text_state = self._text_state(input_ids, attention_mask)
        magnitude = current.new_zeros(())
        for _ in range(iterations):
            perceived = ((current.float() + 1) * 0.5).clamp(0,1)
            temporal = self.cognitive_core.video_encoder(
                perceived.permute(0,2,1,3,4).contiguous())
            visual_state = temporal.frame_embeddings.mean(dim=1)
            delta, gate = self.generation_feedback(text_state, visual_state)
            applied = delta * gate * correction_scale
            latent = self.video_generator.encode_frames(current)
            latent = latent + applied.to(latent.dtype)[:, :, None, None, None]
            current = self.video_generator.decode_video_latents(latent)
            magnitude = applied.float().norm(dim=-1).mean()
        return RefinementOutput(current, initial, magnitude, iterations)
