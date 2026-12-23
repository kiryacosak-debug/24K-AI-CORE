"""Native spatiotemporal latent-flow backbone for video research.

This is an independently initialized architecture, not a pretrained generator.
It predicts velocity over [B,C,T,H,W] latent clips and requires compatible
trained weights plus a latent autoencoder/text encoder for useful generation.
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def _sinusoidal(values: Tensor, dim: int) -> Tensor:
    half = dim // 2
    if half == 0:
        return values[..., None]
    frequencies = torch.exp(
        -math.log(10_000.0) * torch.arange(
            half, device=values.device, dtype=torch.float32
        ) / max(half, 1)
    )
    angles = values.float()[..., None] * frequencies
    result = torch.cat((angles.sin(), angles.cos()), dim=-1)
    return F.pad(result, (0, dim - result.shape[-1])) if result.shape[-1] < dim else result[..., :dim]


def spatiotemporal_position_embedding(
    frames: int, height: int, width: int, dim: int, device: torch.device,
) -> Tensor:
    """Factorized temporal and 2D spatial position encoding."""
    t = torch.arange(frames, device=device, dtype=torch.float32)
    y = torch.arange(height, device=device, dtype=torch.float32)
    x = torch.arange(width, device=device, dtype=torch.float32)
    temporal = _sinusoidal(t, dim)
    spatial_y = _sinusoidal(y, dim)
    spatial_x = _sinusoidal(x, dim)
    grid = (
        temporal[:, None, None, :] +
        spatial_y[None, :, None, :] +
        spatial_x[None, None, :, :]
    )
    return grid.reshape(1, frames * height * width, dim)


class VideoFlowBlock(nn.Module):
    """Factorized space-time self-attention plus text cross-attention."""

    def __init__(self, width: int, heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.width = width
        self.heads = heads
        self.norm_temporal = nn.LayerNorm(width)
        self.temporal = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm_spatial = nn.LayerNorm(width)
        self.spatial = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm_text = nn.LayerNorm(width)
        self.text = nn.MultiheadAttention(width, heads, batch_first=True)
        # Keep identity retrieval separate from language and motion tokens.
        # Every denoising block gets a direct identity-preservation path.
        self.norm_identity = nn.LayerNorm(width)
        self.identity_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.identity_gate = nn.Parameter(torch.tensor(0.1))
        self.norm_pose = nn.LayerNorm(width)
        self.pose_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.pose_gate = nn.Parameter(torch.tensor(0.1))
        hidden = int(width * mlp_ratio)
        self.norm_mlp = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width)
        )
        self.time_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(width, width * 4)
        )
        nn.init.zeros_(self.time_modulation[-1].weight)
        nn.init.zeros_(self.time_modulation[-1].bias)

    def forward(
        self, tokens: Tensor, time_condition: Tensor, *,
        frames: int, spatial_tokens: int,
        text_context: Optional[Tensor] = None,
        text_mask: Optional[Tensor] = None,
        identity_context: Optional[Tensor] = None,
        pose_context: Optional[Tensor] = None,
    ) -> Tensor:
        batch, count, width = tokens.shape
        if count != frames * spatial_tokens:
            raise ValueError("token count does not match temporal/spatial grid")
        shift, scale, gate_temporal, gate_spatial = self.time_modulation(
            time_condition
        ).chunk(4, dim=-1)
        normalized = self.norm_temporal(tokens) * (1 + scale[:, None]) + shift[:, None]
        temporal = normalized.reshape(
            batch, frames, spatial_tokens, width
        ).permute(0, 2, 1, 3).reshape(batch * spatial_tokens, frames, width)
        temporal = self.temporal(temporal, temporal, temporal, need_weights=False)[0]
        temporal = temporal.reshape(
            batch, spatial_tokens, frames, width
        ).permute(0, 2, 1, 3).reshape(batch, count, width)
        tokens = tokens + gate_temporal[:, None] * temporal

        spatial = self.norm_spatial(tokens).reshape(
            batch * frames, spatial_tokens, width
        )
        spatial = self.spatial(spatial, spatial, spatial, need_weights=False)[0]
        spatial = spatial.reshape(batch, count, width)
        tokens = tokens + gate_spatial[:, None] * spatial

        if text_context is not None:
            padding = ~text_mask.to(dtype=torch.bool, device=text_context.device) if text_mask is not None else None
            text = self.text(
                self.norm_text(tokens), text_context, text_context,
                key_padding_mask=padding, need_weights=False,
            )[0]
            tokens = tokens + text

        if identity_context is not None:
            identity = self.identity_attention(
                self.norm_identity(tokens), identity_context, identity_context,
                need_weights=False,
            )[0]
            tokens = tokens + self.identity_gate.tanh() * identity

        if pose_context is not None:
            pose = self.pose_attention(
                self.norm_pose(tokens), pose_context, pose_context,
                need_weights=False,
            )[0]
            tokens = tokens + self.pose_gate.tanh() * pose

        return tokens + self.mlp(self.norm_mlp(tokens))


class VideoFlowDiT(nn.Module):
    """Native latent video transformer predicting spatiotemporal flow velocity."""

    architecture_id = "24k-video-flow-dit"
    architecture_revision = "3"

    def __init__(
        self, *, latent_channels: int = 16, width: int = 512,
        depth: int = 8, heads: int = 8, patch_size: int = 2,
        temporal_patch_size: int = 1, context_dim: int = 768,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        if min(latent_channels, width, depth, heads, patch_size,
               temporal_patch_size, context_dim) <= 0:
            raise ValueError("all model dimensions must be positive")
        self.latent_channels = latent_channels
        self.width = width
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.patch_embed = nn.Conv3d(
            latent_channels, width,
            kernel_size=(temporal_patch_size, patch_size, patch_size),
            stride=(temporal_patch_size, patch_size, patch_size),
        )
        self.time_embed = nn.Sequential(
            nn.Linear(width, width * 4), nn.SiLU(), nn.Linear(width * 4, width)
        )
        self.text_projection = nn.Linear(context_dim, width)
        self.identity_projection = nn.Linear(512, width)
        self.pose_projection = nn.Linear(3, width)
        self.blocks = nn.ModuleList(
            VideoFlowBlock(width, heads, mlp_ratio) for _ in range(depth)
        )
        self.final_norm = nn.LayerNorm(width)
        self.output_projection = nn.Linear(
            width,
            latent_channels * temporal_patch_size * patch_size * patch_size,
        )
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(
        self, noisy_latents: Tensor, time: Tensor, *,
        text_context: Optional[Tensor] = None,
        text_mask: Optional[Tensor] = None,
        identity_features: Optional[Tensor] = None,
        pose_keypoints: Optional[Tensor] = None,
    ) -> Tensor:
        if noisy_latents.ndim != 5:
            raise ValueError("video latents must have shape [B,C,T,H,W]")
        batch, channels, frames, height, width = noisy_latents.shape
        if channels != self.latent_channels:
            raise ValueError("video latent channel count mismatch")
        pt, ph, pw = self.temporal_patch_size, self.patch_size, self.patch_size
        if frames % pt or height % ph or width % pw:
            raise ValueError("T,H,W must be divisible by temporal/spatial patch sizes")
        if not torch.isfinite(noisy_latents).all():
            raise ValueError("video latents must be finite")
        if time.ndim == 0:
            time = time.expand(batch)
        if time.shape != (batch,) or not torch.isfinite(time).all():
            raise ValueError("time must be finite scalar or [batch]")
        if text_context is not None:
            if text_context.ndim != 3 or text_context.shape[0] != batch:
                raise ValueError("text_context must have shape [B,N,D]")
            if text_mask is not None:
                if text_mask.shape != text_context.shape[:2]:
                    raise ValueError("text_mask must match [B,N]")
                if not torch.all(text_mask.bool().any(dim=1)):
                    raise ValueError("each text sequence needs an unmasked token")
            text_context = self.text_projection(text_context)
        elif text_mask is not None:
            raise ValueError("text_mask cannot be supplied without text_context")

        identity_context = None
        if identity_features is not None:
            if identity_features.ndim != 3 or identity_features.shape[0] != batch or identity_features.shape[-1] != 512:
                raise ValueError("identity_features must have shape [B,N,512]")
            if identity_features.shape[1] < 1 or identity_features.shape[1] > 256:
                raise ValueError("identity_features token count must be between 1 and 256")
            if not torch.is_floating_point(identity_features) or not torch.isfinite(identity_features).all():
                raise ValueError("identity_features must be finite floating-point values")
            identity_context = self.identity_projection(identity_features.to(
                device=noisy_latents.device, dtype=self.identity_projection.weight.dtype,
            ))
        pose_context = None
        if pose_keypoints is not None:
            if pose_keypoints.ndim != 4 or pose_keypoints.shape[0] != batch or pose_keypoints.shape[1] != frames or pose_keypoints.shape[-1] != 3:
                raise ValueError("pose_keypoints must have shape [B,T,K,3]")
            if pose_keypoints.shape[2] < 1 or pose_keypoints.shape[2] > 512:
                raise ValueError("pose_keypoints count must be between 1 and 512")
            if not torch.is_floating_point(pose_keypoints) or not torch.isfinite(pose_keypoints).all():
                raise ValueError("pose_keypoints must be finite floating-point values")
            pose_context = self.pose_projection(pose_keypoints.reshape(batch, -1, 3).to(
                device=noisy_latents.device, dtype=self.pose_projection.weight.dtype,
            ))

        patches = self.patch_embed(noisy_latents)
        _, _, grid_t, grid_h, grid_w = patches.shape
        spatial_tokens = grid_h * grid_w
        tokens = patches.flatten(2).transpose(1, 2)
        tokens = tokens + spatiotemporal_position_embedding(
            grid_t, grid_h, grid_w, self.width, tokens.device
        )
        frequencies = torch.exp(
            -math.log(10_000.0) *
            torch.arange(self.width // 2, device=time.device, dtype=torch.float32) /
            max(self.width // 2, 1)
        )
        angles = time.float()[:, None] * frequencies[None, :]
        time_features = torch.cat((angles.cos(), angles.sin()), dim=-1)
        if time_features.shape[-1] < self.width:
            time_features = F.pad(time_features, (0, self.width - time_features.shape[-1]))
        condition = self.time_embed(time_features.to(dtype=tokens.dtype))
        for block in self.blocks:
            tokens = block(
                tokens, condition, frames=grid_t, spatial_tokens=spatial_tokens,
                text_context=text_context, text_mask=text_mask,
                identity_context=identity_context, pose_context=pose_context,
            )
        patches_out = self.output_projection(self.final_norm(tokens))
        patches_out = patches_out.reshape(
            batch, grid_t, grid_h, grid_w, pt, ph, pw, channels
        )
        return patches_out.permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(
            batch, channels, frames, height, width
        )


def sample_video_flow(
    model: VideoFlowDiT, *, shape: tuple[int, int, int, int, int],
    steps: int, device: torch.device, generator: torch.Generator,
    text_context: Optional[Tensor] = None,
    text_mask: Optional[Tensor] = None,
    identity_features: Optional[Tensor] = None,
    pose_keypoints: Optional[Tensor] = None,
    on_step: Optional[Callable[[int, int], None]] = None,
) -> Tensor:
    """Deterministic Euler integration from Gaussian latent video noise."""
    if len(shape) != 5 or any(type(value) is not int or value <= 0 for value in shape):
        raise ValueError("shape must be positive [B,C,T,H,W]")
    if shape[1] != model.latent_channels:
        raise ValueError("latent channel count does not match model")
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    if not isinstance(device, torch.device):
        raise TypeError("device must be a torch.device")
    pt, ph = model.temporal_patch_size, model.patch_size
    if shape[2] % pt or shape[3] % ph or shape[4] % ph:
        raise ValueError("video latent dimensions must align with model patch sizes")
    parameter = next(model.parameters())
    if parameter.device != device:
        raise ValueError("model and sampling device must match")
    latents = torch.randn(shape, device=device, dtype=parameter.dtype, generator=generator)
    batch = shape[0]
    dt = 1.0 / steps
    for index in range(steps):
        time = torch.full((batch,), index * dt, device=device, dtype=torch.float32)
        velocity = model(
            latents, time, text_context=text_context, text_mask=text_mask,
            identity_features=identity_features, pose_keypoints=pose_keypoints,
        )
        latents = latents + velocity * dt
        if on_step is not None:
            on_step(index + 1, steps)
    return latents
