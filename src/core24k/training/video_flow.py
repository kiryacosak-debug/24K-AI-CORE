"""Native flow-matching objective and optimizer step for 24K video latents.

Training consumes rights-cleared latent clips and optional aligned text context.
No external video generator or pretrained weights are called here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class VideoFlowLoss:
    total: Tensor
    velocity: Tensor
    temporal_velocity: Tensor


def video_flow_matching_loss(
    model: nn.Module,
    clean_video_latents: Tensor,
    *,
    text_context: Tensor | None = None,
    text_mask: Tensor | None = None,
    identity_features: Tensor | None = None,
    pose_keypoints: Tensor | None = None,
    temporal_weight: float = 0.1,
    generator: torch.Generator | None = None,
) -> VideoFlowLoss:
    """Rectified-flow objective with an explicit temporal-derivative term.

    clean_video_latents uses [B,C,T,H,W]. The target velocity is the straight
    path from Gaussian noise to the clean latent clip. The temporal term
    matches adjacent-frame velocity differences, discouraging flicker-prone
    framewise solutions without claiming perceptual quality by itself.
    """
    if clean_video_latents.ndim != 5:
        raise ValueError("clean_video_latents must have shape [B,C,T,H,W]")
    if not torch.is_floating_point(clean_video_latents):
        raise TypeError("video latents must be floating point")
    if not torch.isfinite(clean_video_latents).all():
        raise ValueError("video latents must be finite")
    if clean_video_latents.shape[2] < 2:
        raise ValueError("video training requires at least two frames")
    if not torch.isfinite(torch.tensor(temporal_weight)) or temporal_weight < 0:
        raise ValueError("temporal_weight must be finite and non-negative")
    batch = clean_video_latents.shape[0]
    if batch < 1:
        raise ValueError("video batch cannot be empty")
    noise = torch.randn(
        clean_video_latents.shape, device=clean_video_latents.device,
        dtype=clean_video_latents.dtype, generator=generator,
    )
    time = torch.rand(
        (batch,), device=clean_video_latents.device,
        dtype=torch.float32, generator=generator,
    )
    broadcast_time = time.to(clean_video_latents.dtype).view(batch, 1, 1, 1, 1)
    noisy = noise * (1 - broadcast_time) + clean_video_latents * broadcast_time
    target_velocity = clean_video_latents - noise
    predicted_velocity = model(
        noisy, time, text_context=text_context, text_mask=text_mask,
        identity_features=identity_features, pose_keypoints=pose_keypoints,
    )
    if predicted_velocity.shape != target_velocity.shape:
        raise RuntimeError("video model output shape differs from target velocity")
    if not torch.isfinite(predicted_velocity).all():
        raise RuntimeError("video model produced non-finite velocity")
    velocity_loss = torch.nn.functional.mse_loss(
        predicted_velocity.float(), target_velocity.float()
    )
    predicted_delta = predicted_velocity[:, :, 1:] - predicted_velocity[:, :, :-1]
    target_delta = target_velocity[:, :, 1:] - target_velocity[:, :, :-1]
    temporal_loss = torch.nn.functional.mse_loss(
        predicted_delta.float(), target_delta.float()
    )
    total = velocity_loss + temporal_weight * temporal_loss
    return VideoFlowLoss(total, velocity_loss, temporal_loss)


def train_video_flow_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    clean_video_latents: Tensor,
    *,
    text_context: Tensor | None = None,
    text_mask: Tensor | None = None,
    identity_features: Tensor | None = None,
    pose_keypoints: Tensor | None = None,
    temporal_weight: float = 0.1,
    gradient_clip_norm: float = 1.0,
    generator: torch.Generator | None = None,
) -> VideoFlowLoss:
    """Perform one finite-checked native optimization step."""
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch optimizer")
    if not torch.isfinite(torch.tensor(gradient_clip_norm)) or gradient_clip_norm <= 0:
        raise ValueError("gradient_clip_norm must be finite and positive")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses = video_flow_matching_loss(
        model, clean_video_latents,
        text_context=text_context, text_mask=text_mask,
        identity_features=identity_features, pose_keypoints=pose_keypoints,
        temporal_weight=temporal_weight, generator=generator,
    )
    if not torch.isfinite(losses.total):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("video flow loss is non-finite")
    losses.total.backward()
    parameters = [parameter for parameter in model.parameters() if parameter.grad is not None]
    if not parameters or any(not torch.isfinite(parameter.grad).all() for parameter in parameters):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("video model gradients are missing or non-finite")
    torch.nn.utils.clip_grad_norm_(parameters, gradient_clip_norm, error_if_nonfinite=True)
    optimizer.step()
    return losses
