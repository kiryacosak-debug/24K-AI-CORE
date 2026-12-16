"""A small, trainable latent Flow-DiT research backbone.

This is an original baseline implementation, not a pretrained generator. It operates
on latent tensors and requires a separately selected/licensed text encoder and VAE.
"""
from __future__ import annotations

import math
from typing import Callable, Mapping, Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from ..conditioning.tokenizers import VisualConditionTokenizer


def timestep_embedding(t: Tensor, dim: int, max_period: int = 10_000) -> Tensor:
    """Sinusoidal embedding for continuous flow time in [0, 1]."""
    half = dim // 2
    if half == 0:
        return t[:, None]
    frequencies = torch.exp(
        -math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half
    )
    angles = t.float()[:, None] * frequencies[None, :] * max_period ** 0.0
    embedding = torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1)
    if dim % 2:
        embedding = F.pad(embedding, (0, 1))
    return embedding


def spatial_position_embedding(height: int, width: int, dim: int, device: torch.device) -> Tensor:
    """2D sine/cosine position encoding; supports variable latent resolutions."""
    quarter = max(1, dim // 4)
    y = torch.arange(height, device=device, dtype=torch.float32)
    x = torch.arange(width, device=device, dtype=torch.float32)
    omega = torch.arange(quarter, device=device, dtype=torch.float32) / quarter
    omega = 1.0 / (10_000 ** omega)
    yy = y[:, None] * omega[None, :]
    xx = x[:, None] * omega[None, :]
    y_emb = torch.cat((yy.sin(), yy.cos()), dim=-1)
    x_emb = torch.cat((xx.sin(), xx.cos()), dim=-1)
    y_grid = y_emb[:, None, :].expand(height, width, -1)
    x_grid = x_emb[None, :, :].expand(height, width, -1)
    pos = torch.cat((y_grid, x_grid), dim=-1).reshape(1, height * width, -1)
    if pos.shape[-1] < dim:
        pos = F.pad(pos, (0, dim - pos.shape[-1]))
    return pos[..., :dim]


class FlowDiTBlock(nn.Module):
    """Transformer block with timestep-adaptive modulation and text cross-attention."""

    def __init__(self, width: int, heads: int, mlp_ratio: float = 4.0,
                 visual_branches: tuple[str, ...] = ()) -> None:
        super().__init__()
        self.norm_self = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.self_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm_cross = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.cross_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.visual_attentions = nn.ModuleDict({
            name: nn.MultiheadAttention(width, heads, batch_first=True)
            for name in visual_branches
        })
        self.visual_gates = nn.ParameterDict({
            name: nn.Parameter(torch.zeros(())) for name in visual_branches
        })
        self.norm_mlp = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        hidden = int(width * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.GELU(approximate="tanh"),
                                 nn.Linear(hidden, width))
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, width * 9))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, tokens: Tensor, time_condition: Tensor,
                context: Optional[Tensor], context_mask: Optional[Tensor] = None,
                visual_contexts: Optional[Mapping[str, Tensor]] = None,
                visual_masks: Optional[Mapping[str, Tensor]] = None) -> Tensor:
        values = self.modulation(time_condition).chunk(9, dim=-1)
        shift_s, scale_s, gate_s, shift_c, scale_c, gate_c, shift_m, scale_m, gate_m = values
        normalized = self.norm_self(tokens) * (1 + scale_s[:, None]) + shift_s[:, None]
        attended = self.self_attention(normalized, normalized, normalized, need_weights=False)[0]
        tokens = tokens + gate_s[:, None] * attended
        if context is not None:
            query = self.norm_cross(tokens) * (1 + scale_c[:, None]) + shift_c[:, None]
            key_padding_mask = ~context_mask.to(device=context.device, dtype=torch.bool) if context_mask is not None else None
            crossed = self.cross_attention(
                query, context, context, key_padding_mask=key_padding_mask, need_weights=False
            )[0]
            tokens = tokens + gate_c[:, None] * crossed
        if visual_contexts:
            for name, visual_context in visual_contexts.items():
                mask = visual_masks.get(name) if visual_masks is not None else None
                padding = ~mask.to(device=visual_context.device, dtype=torch.bool) if mask is not None else None
                visual = self.visual_attentions[name](
                    self.norm_cross(tokens), visual_context, visual_context,
                    key_padding_mask=padding, need_weights=False
                )[0]
                tokens = tokens + self.visual_gates[name] * visual
        normalized = self.norm_mlp(tokens) * (1 + scale_m[:, None]) + shift_m[:, None]
        return tokens + gate_m[:, None] * self.mlp(normalized)


class FlowDiT(nn.Module):
    """Latent-space diffusion-transformer backbone predicting flow velocity."""

    architecture_id = "24k-flow-dit"
    architecture_revision = "1"

    def __init__(self, *, latent_channels: int = 16, width: int = 512,
                 depth: int = 8, heads: int = 8, patch_size: int = 2,
                 context_dim: int = 768, mlp_ratio: float = 4.0,
                 visual_context_dims: Optional[Mapping[str, int]] = None,
                 visual_input_dims: Optional[Mapping[str, int]] = None,
                 visual_spatial_patch_size: int = 8) -> None:
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        if min(latent_channels, width, depth, heads, patch_size, context_dim) <= 0:
            raise ValueError("all model dimensions must be positive")
        self.latent_channels = latent_channels
        self.checkpoint_sha256: str | None = None
        self.patch_size = patch_size
        self.width = width
        self.patch_embed = nn.Conv2d(latent_channels, width, patch_size, stride=patch_size)
        self.time_embed = nn.Sequential(nn.Linear(width, width * 4), nn.SiLU(),
                                         nn.Linear(width * 4, width))
        self.context_projection = nn.Linear(context_dim, width)
        allowed_visual = {"identity", "pose", "depth", "edit"}
        visual_context_dims = dict(visual_context_dims or {})
        unknown = set(visual_context_dims) - allowed_visual
        if unknown:
            raise ValueError(f"unknown visual conditioning branches: {sorted(unknown)}")
        if any(dimension <= 0 for dimension in visual_context_dims.values()):
            raise ValueError("visual context dimensions must be positive")
        self.visual_context_dims = visual_context_dims
        visual_input_dims = dict(visual_input_dims or {})
        if set(visual_input_dims) - set(visual_context_dims):
            raise ValueError("visual input branches must have configured visual context branches")
        self.visual_tokenizer = (
            VisualConditionTokenizer(visual_input_dims, visual_context_dims,
                                     spatial_patch_size=visual_spatial_patch_size)
            if visual_input_dims else None
        )
        self.visual_projections = nn.ModuleDict({
            name: nn.Linear(dimension, width)
            for name, dimension in visual_context_dims.items()
        })
        visual_names = tuple(visual_context_dims)
        self.blocks = nn.ModuleList(
            FlowDiTBlock(width, heads, mlp_ratio, visual_names) for _ in range(depth)
        )
        self.final_norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.final_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, width * 2))
        self.output_projection = nn.Linear(width, patch_size * patch_size * latent_channels)
        nn.init.zeros_(self.final_modulation[-1].weight)
        nn.init.zeros_(self.final_modulation[-1].bias)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(self, noisy_latents: Tensor, time: Tensor,
                context: Optional[Tensor] = None,
                context_mask: Optional[Tensor] = None,
                visual_contexts: Optional[Mapping[str, Tensor]] = None,
                visual_masks: Optional[Mapping[str, Tensor]] = None,
                visual_inputs: Optional[Mapping[str, Tensor]] = None) -> Tensor:
        if noisy_latents.ndim != 4:
            raise ValueError("noisy_latents must have shape [batch, channels, height, width]")
        batch, channels, height, width = noisy_latents.shape
        if channels != self.latent_channels:
            raise ValueError(f"expected {self.latent_channels} latent channels, got {channels}")
        patch = self.patch_size
        if height % patch or width % patch:
            raise ValueError("latent height and width must be divisible by patch_size")
        if time.ndim == 0:
            time = time.expand(batch)
        if time.shape != (batch,):
            raise ValueError("time must be a scalar or a [batch] tensor")
        tokens_map = self.patch_embed(noisy_latents)
        grid_h, grid_w = tokens_map.shape[-2:]
        tokens = tokens_map.flatten(2).transpose(1, 2)
        tokens = tokens + spatial_position_embedding(grid_h, grid_w, self.width, tokens.device)
        time_condition = self.time_embed(timestep_embedding(time, self.width).to(tokens.dtype))
        if context_mask is not None:
            if context is None:
                raise ValueError("context_mask cannot be supplied without context")
            if context_mask.shape != context.shape[:2]:
                raise ValueError("context_mask must match [batch, context_tokens]")
            if not torch.all(context_mask.to(dtype=torch.bool).any(dim=1)):
                raise ValueError("each context sequence must contain at least one unmasked token")
        if visual_inputs is not None:
            if self.visual_tokenizer is None:
                raise ValueError("visual_inputs supplied but no visual_input_dims were configured")
            encoded_contexts, encoded_masks = self.visual_tokenizer(visual_inputs)
            overlap = set(encoded_contexts) & set(visual_contexts or {})
            if overlap:
                raise ValueError(f"visual inputs and pre-tokenized contexts overlap: {sorted(overlap)}")
            visual_contexts = {**(visual_contexts or {}), **encoded_contexts}
            visual_masks = {**(visual_masks or {}), **encoded_masks}
        projected_context = self.context_projection(context) if context is not None else None
        projected_visual: dict[str, Tensor] = {}
        if visual_contexts:
            unknown = set(visual_contexts) - set(self.visual_context_dims)
            if unknown:
                raise ValueError(f"unconfigured visual conditioning branches: {sorted(unknown)}")
            for name, values in visual_contexts.items():
                if values.ndim != 3 or values.shape[0] != batch:
                    raise ValueError(f"{name} visual context must have shape [batch, tokens, dim]")
                if values.shape[-1] != self.visual_context_dims[name]:
                    raise ValueError(f"{name} visual context dimension mismatch")
                mask = visual_masks.get(name) if visual_masks is not None else None
                if mask is not None:
                    if mask.shape != values.shape[:2]:
                        raise ValueError(f"{name} visual mask must match [batch, tokens]")
                    if not torch.all(mask.to(dtype=torch.bool).any(dim=1)):
                        raise ValueError(f"{name} visual context has an entirely masked sequence")
                projected_visual[name] = self.visual_projections[name](values)
        if visual_masks and not visual_contexts:
            raise ValueError("visual_masks cannot be supplied without visual_contexts")
        if visual_masks and set(visual_masks) - set(projected_visual):
            raise ValueError("visual mask supplied for a missing visual branch")
        for block in self.blocks:
            tokens = block(tokens, time_condition, projected_context, context_mask,
                           projected_visual, visual_masks)
        shift, scale = self.final_modulation(time_condition).chunk(2, dim=-1)
        tokens = self.final_norm(tokens) * (1 + scale[:, None]) + shift[:, None]
        patches = self.output_projection(tokens)
        patches = patches.reshape(batch, grid_h, grid_w, patch, patch, channels)
        return patches.permute(0, 5, 1, 3, 2, 4).reshape(batch, channels, height, width)


def flow_matching_loss(model: FlowDiT, clean_latents: Tensor,
                       context: Optional[Tensor] = None,
                       time: Optional[Tensor] = None,
                       noise: Optional[Tensor] = None,
                       context_mask: Optional[Tensor] = None,
                       visual_contexts: Optional[Mapping[str, Tensor]] = None,
                       visual_masks: Optional[Mapping[str, Tensor]] = None,
                       visual_inputs: Optional[Mapping[str, Tensor]] = None) -> Tensor:
    """Rectified-flow objective: x_t=(1-t)x_data+t*noise; target=noise-data."""
    if noise is None:
        noise = torch.randn_like(clean_latents)
    if time is None:
        time = torch.rand(clean_latents.shape[0], device=clean_latents.device)
    time_view = time.reshape(-1, 1, 1, 1).to(clean_latents.dtype)
    noisy = (1 - time_view) * clean_latents + time_view * noise
    target_velocity = noise - clean_latents
    predicted_velocity = model(noisy, time, context, context_mask, visual_contexts, visual_masks,
                               visual_inputs)
    return F.mse_loss(predicted_velocity.float(), target_velocity.float())


@torch.no_grad()
def sample_flow(model: FlowDiT, *, shape: tuple[int, int, int, int],
                context: Optional[Tensor] = None, steps: int = 30,
                device: Optional[torch.device] = None,
                generator: Optional[torch.Generator] = None,
                context_mask: Optional[Tensor] = None,
                visual_contexts: Optional[Mapping[str, Tensor]] = None,
                visual_masks: Optional[Mapping[str, Tensor]] = None,
                visual_inputs: Optional[Mapping[str, Tensor]] = None,
                source_latents: Optional[Tensor] = None,
                latent_edit_mask: Optional[Tensor] = None,
                on_step: Optional[Callable[[int, int], None]] = None) -> Tensor:
    """Euler integration from Gaussian noise at t=1 down to data at t=0."""
    if steps < 1:
        raise ValueError("steps must be positive")
    parameter = next(model.parameters())
    device = device or parameter.device
    sample = torch.randn(shape, device=device, dtype=parameter.dtype, generator=generator)
    initial_noise = sample.clone()
    if (source_latents is None) != (latent_edit_mask is None):
        raise ValueError("source_latents and latent_edit_mask must be supplied together")
    if source_latents is not None:
        if source_latents.shape != sample.shape:
            raise ValueError("source_latents must match the requested latent shape")
        source_latents = source_latents.to(device=device, dtype=parameter.dtype)
        if latent_edit_mask is None or latent_edit_mask.ndim != 4:
            raise ValueError("latent_edit_mask must have shape [B,1,H,W] or [B,C,H,W]")
        if latent_edit_mask.shape[0] != shape[0] or latent_edit_mask.shape[-2:] != shape[-2:]:
            raise ValueError("latent_edit_mask batch and spatial dimensions must match latents")
        if latent_edit_mask.shape[1] not in (1, shape[1]):
            raise ValueError("latent_edit_mask channels must be 1 or match latent channels")
        latent_edit_mask = latent_edit_mask.to(device=device, dtype=parameter.dtype)
        if not torch.isfinite(latent_edit_mask).all() or torch.any(
            (latent_edit_mask < 0) | (latent_edit_mask > 1)
        ):
            raise ValueError("latent_edit_mask values must be finite and in [0,1]")
    times = torch.linspace(1.0, 0.0, steps + 1, device=device)
    for index in range(steps):
        current = times[index].expand(shape[0])
        delta = times[index + 1] - times[index]
        sample = sample + delta * model(sample, current, context, context_mask,
                                        visual_contexts, visual_masks, visual_inputs)
        if source_latents is not None and latent_edit_mask is not None:
            next_time = times[index + 1]
            known_region = (1 - next_time) * source_latents + next_time * initial_noise
            sample = latent_edit_mask * sample + (1 - latent_edit_mask) * known_region
        if on_step is not None:
            on_step(index + 1, steps)
    return sample
