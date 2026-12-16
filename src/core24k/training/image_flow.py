"""Native image rectified-flow training for 24K FlowDiT.

The objective trains latent image synthesis and optional edit-region preservation.
Identity, pose, depth, and reference-image inputs are encoded by FlowDiT's
configured visual branches; this module does not call external generators.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor, nn

from core24k.models.flow_dit import FlowDiT


@dataclass(frozen=True)
class ImageFlowLoss:
    total: Tensor
    flow: Tensor
    preservation: Tensor


def image_flow_matching_loss(
    model: FlowDiT,
    clean_latents: Tensor,
    *,
    context: Tensor | None = None,
    context_mask: Tensor | None = None,
    visual_inputs: Mapping[str, Tensor] | None = None,
    source_latents: Tensor | None = None,
    preserve_mask: Tensor | None = None,
    preservation_weight: float = 0.0,
    generator: torch.Generator | None = None,
) -> ImageFlowLoss:
    """Train flow velocity and, for editing, preserve explicitly protected areas.

    Flow path: x_t=(1-t)*clean+t*noise; target velocity=noise-clean.
    Since x_0 estimate is x_t-t*v, the preservation term compares that estimate
    with source latents only where preserve_mask is one.
    """
    if clean_latents.ndim != 4 or clean_latents.shape[1] != model.latent_channels:
        raise ValueError("clean_latents must be [B, configured_channels, H, W]")
    if not torch.is_floating_point(clean_latents) or not torch.isfinite(clean_latents).all():
        raise ValueError("clean latents must be finite floating point")
    if not torch.isfinite(torch.tensor(preservation_weight)) or preservation_weight < 0:
        raise ValueError("preservation_weight must be finite and non-negative")
    editing = source_latents is not None or preserve_mask is not None
    if (source_latents is None) != (preserve_mask is None):
        raise ValueError("source_latents and preserve_mask must be supplied together")
    if editing and preservation_weight <= 0:
        raise ValueError("editing preservation requires a positive preservation_weight")
    if not editing and preservation_weight != 0:
        raise ValueError("preservation_weight requires source_latents and preserve_mask")
    if source_latents is not None:
        if source_latents.shape != clean_latents.shape:
            raise ValueError("source_latents must match clean_latents")
        if not torch.isfinite(source_latents).all():
            raise ValueError("source_latents must be finite")
        if preserve_mask is None or preserve_mask.ndim != 4:
            raise ValueError("preserve_mask must have shape [B,1,H,W] or [B,C,H,W]")
        if preserve_mask.shape[0] != clean_latents.shape[0] or preserve_mask.shape[-2:] != clean_latents.shape[-2:]:
            raise ValueError("preserve_mask batch and spatial dimensions must match")
        if preserve_mask.shape[1] not in (1, clean_latents.shape[1]):
            raise ValueError("preserve_mask channels must be one or match latent channels")
        if not torch.isfinite(preserve_mask).all() or torch.any((preserve_mask < 0) | (preserve_mask > 1)):
            raise ValueError("preserve_mask must be finite and in [0,1]")

    batch = clean_latents.shape[0]
    noise = torch.randn(
        clean_latents.shape, device=clean_latents.device,
        dtype=clean_latents.dtype, generator=generator,
    )
    time = torch.rand(batch, device=clean_latents.device, dtype=torch.float32, generator=generator)
    t = time.to(clean_latents.dtype).view(batch, 1, 1, 1)
    noisy = (1 - t) * clean_latents + t * noise
    target_velocity = noise - clean_latents
    predicted = model(
        noisy, time, context=context, context_mask=context_mask,
        visual_inputs=visual_inputs,
    )
    if predicted.shape != target_velocity.shape or not torch.isfinite(predicted).all():
        raise RuntimeError("FlowDiT produced invalid velocity predictions")
    flow_loss = torch.nn.functional.mse_loss(predicted.float(), target_velocity.float())
    preservation_loss = flow_loss.new_zeros(())
    if source_latents is not None and preserve_mask is not None:
        estimate_clean = noisy - t * predicted
        source = source_latents.to(device=estimate_clean.device, dtype=estimate_clean.dtype)
        mask = preserve_mask.to(device=estimate_clean.device, dtype=estimate_clean.dtype)
        squared = (estimate_clean.float() - source.float()).square() * mask.float()
        denominator = mask.float().expand_as(squared).sum().clamp_min(1.0)
        preservation_loss = squared.sum() / denominator
    total = flow_loss + preservation_weight * preservation_loss
    return ImageFlowLoss(total, flow_loss, preservation_loss)


def train_image_flow_step(
    model: FlowDiT,
    optimizer: torch.optim.Optimizer,
    clean_latents: Tensor,
    *,
    context: Tensor | None = None,
    context_mask: Tensor | None = None,
    visual_inputs: Mapping[str, Tensor] | None = None,
    source_latents: Tensor | None = None,
    preserve_mask: Tensor | None = None,
    preservation_weight: float = 0.0,
    gradient_clip_norm: float = 1.0,
    generator: torch.Generator | None = None,
) -> ImageFlowLoss:
    """Execute one finite-checked optimizer step for the native image backbone."""
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch optimizer")
    if not torch.isfinite(torch.tensor(gradient_clip_norm)) or gradient_clip_norm <= 0:
        raise ValueError("gradient_clip_norm must be finite and positive")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses = image_flow_matching_loss(
        model, clean_latents, context=context, context_mask=context_mask,
        visual_inputs=visual_inputs, source_latents=source_latents,
        preserve_mask=preserve_mask, preservation_weight=preservation_weight,
        generator=generator,
    )
    if not torch.isfinite(losses.total):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("image flow loss is non-finite")
    losses.total.backward()
    parameters = [parameter for parameter in model.parameters() if parameter.grad is not None]
    if not parameters or any(not torch.isfinite(parameter.grad).all() for parameter in parameters):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("FlowDiT gradients are missing or non-finite")
    torch.nn.utils.clip_grad_norm_(parameters, gradient_clip_norm, error_if_nonfinite=True)
    optimizer.step()
    return losses
