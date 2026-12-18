"""End-to-end native text-conditioned video generation using shared 24K latents."""
from __future__ import annotations

import torch
from torch import Tensor, nn

from .latent_autoencoder import NativeLatentAutoencoder
from .text_encoder import NativeTextEncoder
from .video_flow_dit import VideoFlowDiT, sample_video_flow


class NativeVideoGenerator(nn.Module):
    """Compose the native text encoder, shared image VAE, and temporal flow DiT.

    The same latent space is used for still images and video frames. All modules
    initialize from scratch; meaningful output requires training on licensed clips.
    """

    architecture_id = "24k-native-video-generator"
    architecture_revision = "3"

    def __init__(
        self, *, vocab_size: int, latent_channels: int = 16,
        text_width: int = 512, text_depth: int = 8, text_heads: int = 8,
        context_dim: int = 768, max_sequence_length: int = 512,
        video_width: int = 512, video_depth: int = 8, video_heads: int = 8,
        video_patch_size: int = 2, temporal_patch_size: int = 1,
        vae_base_channels: int = 64, pad_token_id: int = 256,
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
        self.video_flow = VideoFlowDiT(
            latent_channels=latent_channels, width=video_width,
            depth=video_depth, heads=video_heads, patch_size=video_patch_size,
            temporal_patch_size=temporal_patch_size, context_dim=context_dim,
        )

    def encode_prompts(self, input_ids: Tensor, attention_mask: Tensor | None = None):
        return self.text_encoder(input_ids, attention_mask)

    def encode_frames(self, frames: Tensor) -> Tensor:
        """Encode [B,T,3,H,W] RGB frames into [B,C,T,H/8,W/8] shared latents."""
        if frames.ndim != 5 or frames.shape[2] != 3:
            raise ValueError("frames must have shape [batch,time,3,height,width]")
        batch, count, channels, height, width = frames.shape
        if count < 2:
            raise ValueError("video clips must contain at least two frames")
        encoded, _, _ = self.autoencoder.encode(
            frames.reshape(batch * count, channels, height, width), sample=False,
        )
        return encoded.reshape(
            batch, count, self.autoencoder.latent_channels,
            encoded.shape[-2], encoded.shape[-1],
        ).permute(0, 2, 1, 3, 4).contiguous()

    def decode_video_latents(self, latents: Tensor) -> Tensor:
        if latents.ndim != 5 or latents.shape[1] != self.autoencoder.latent_channels:
            raise ValueError("latents must have shape [B,C,T,H,W]")
        batch, channels, count, height, width = latents.shape
        frames = self.autoencoder.decode(
            latents.permute(0, 2, 1, 3, 4).reshape(
                batch * count, channels, height, width,
            )
        )
        return frames.reshape(batch, count, 3, frames.shape[-2], frames.shape[-1])

    @torch.no_grad()
    def generate(
        self, input_ids: Tensor, *, attention_mask: Tensor | None = None,
        frames: int = 16, height: int = 256, width: int = 256,
        steps: int = 30, generator: torch.Generator | None = None,
        identity_features: Tensor | None = None,
        pose_keypoints: Tensor | None = None,
    ) -> Tensor:
        """Generate [B,T,3,H,W] RGB clips from an approved trained checkpoint."""
        if self.generation_ready is not True:
            raise RuntimeError("native video generation requires a verified approved checkpoint")
        if type(frames) is not int or frames < 2:
            raise ValueError("frames must be an integer of at least two")
        if type(height) is not int or type(width) is not int or min(height, width) < 8:
            raise ValueError("height and width must be integers of at least eight")
        factor = self.autoencoder.spatial_downsample_factor
        if height % factor or width % factor:
            raise ValueError("height and width must be divisible by the VAE downsample factor")
        if type(steps) is not int or steps < 1:
            raise ValueError("steps must be a positive integer")
        parameter = next(self.parameters())
        input_ids = input_ids.to(device=parameter.device, dtype=torch.long)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device=parameter.device, dtype=torch.bool)
        text = self.encode_prompts(input_ids, attention_mask)
        if identity_features is not None:
            identity_features = identity_features.to(
                device=parameter.device, dtype=parameter.dtype,
            )
        if pose_keypoints is not None:
            pose_keypoints = pose_keypoints.to(
                device=parameter.device, dtype=parameter.dtype,
            )
        latent_height, latent_width = height // factor, width // factor
        if (frames % self.video_flow.temporal_patch_size or
                latent_height % self.video_flow.patch_size or
                latent_width % self.video_flow.patch_size):
            raise ValueError("latent clip dimensions must align with video patch sizes")
        if generator is None:
            generator = torch.Generator(device=parameter.device)
        latents = sample_video_flow(
            self.video_flow,
            shape=(input_ids.shape[0], self.video_flow.latent_channels,
                   frames, latent_height, latent_width),
            steps=steps, device=parameter.device, generator=generator,
            text_context=text.context_states, text_mask=text.attention_mask,
            identity_features=identity_features, pose_keypoints=pose_keypoints,
        )
        return self.decode_video_latents(latents)
