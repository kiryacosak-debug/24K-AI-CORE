"""Multi-scale, detail-aware training objective for the native 24K image autoencoder."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor
import torch.nn.functional as F

from core24k.models.latent_autoencoder import NativeLatentAutoencoder


@dataclass(frozen=True)
class AutoencoderLoss:
    total: Tensor
    reconstruction: Tensor
    kl: Tensor
    multiscale: Tensor
    detail: Tensor


def _gradient_loss(prediction: Tensor, target: Tensor) -> Tensor:
    """Match horizontal and vertical image gradients without rewarding sharpening alone."""
    pred_x = prediction[..., :, 1:] - prediction[..., :, :-1]
    target_x = target[..., :, 1:] - target[..., :, :-1]
    pred_y = prediction[..., 1:, :] - prediction[..., :-1, :]
    target_y = target[..., 1:, :] - target[..., :-1, :]
    return 0.5 * (
        F.l1_loss(pred_x, target_x) + F.l1_loss(pred_y, target_y)
    )


def latent_autoencoder_loss(
    model: NativeLatentAutoencoder,
    images: Tensor,
    *,
    kl_weight: float = 1e-6,
    multiscale_weight: float = 0.25,
    detail_weight: float = 0.1,
    scale_weights: tuple[float, ...] = (1.0, 0.5, 0.25),
    sample: bool = True,
) -> AutoencoderLoss:
    """Train reconstruction at several spatial scales and preserve local structure.

    The pyramid makes the objective sensitive to both global composition and
    smaller structures. Gradient matching encourages edge/texture continuity;
    it is not a semantic detector and cannot guarantee pores, hair or realism.
    """
    for name, value in (
        ("kl_weight", kl_weight),
        ("multiscale_weight", multiscale_weight),
        ("detail_weight", detail_weight),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be numeric")
        if not isfinite(float(value)) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")
    if not isinstance(scale_weights, tuple) or not scale_weights:
        raise ValueError("scale_weights must be a non-empty tuple")
    if any(
        isinstance(value, bool) or not isinstance(value, (int, float))
        or not isfinite(float(value)) or value <= 0
        for value in scale_weights
    ):
        raise ValueError("scale_weights must contain finite positive numbers")

    output = model(images, sample=sample)
    prediction = output.reconstruction.float()
    target = images.float()
    reconstruction = F.l1_loss(prediction, target)

    pyramid_losses: list[Tensor] = []
    detail_losses: list[Tensor] = []
    weights: list[float] = []
    pred_scale, target_scale = prediction, target
    for level, weight in enumerate(scale_weights):
        if min(pred_scale.shape[-2:]) < 2:
            break
        pyramid_losses.append(F.l1_loss(pred_scale, target_scale))
        detail_losses.append(_gradient_loss(pred_scale, target_scale))
        weights.append(float(weight))
        if level + 1 < len(scale_weights):
            if min(pred_scale.shape[-2:]) < 4:
                break
            pred_scale = F.avg_pool2d(pred_scale, kernel_size=2, stride=2)
            target_scale = F.avg_pool2d(target_scale, kernel_size=2, stride=2)

    normalizer = sum(weights)
    multiscale = sum(
        loss * weight for loss, weight in zip(pyramid_losses, weights)
    ) / normalizer
    detail = sum(
        loss * weight for loss, weight in zip(detail_losses, weights)
    ) / normalizer

    mean = output.posterior_mean.float()
    logvar = output.posterior_logvar.float()
    kl = (-0.5 * (1 + logvar - mean.square() - logvar.exp())).mean()
    total = (
        reconstruction
        + float(multiscale_weight) * multiscale
        + float(detail_weight) * detail
        + float(kl_weight) * kl
    )
    return AutoencoderLoss(total, reconstruction, kl, multiscale, detail)


def train_latent_autoencoder_step(
    model: NativeLatentAutoencoder,
    optimizer: torch.optim.Optimizer,
    images: Tensor,
    *,
    kl_weight: float = 1e-6,
    multiscale_weight: float = 0.25,
    detail_weight: float = 0.1,
    scale_weights: tuple[float, ...] = (1.0, 0.5, 0.25),
    gradient_clip_norm: float = 1.0,
) -> AutoencoderLoss:
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch optimizer")
    if (
        isinstance(gradient_clip_norm, bool)
        or not isinstance(gradient_clip_norm, (int, float))
        or not isfinite(float(gradient_clip_norm))
        or gradient_clip_norm <= 0
    ):
        raise ValueError("gradient_clip_norm must be finite and positive")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses = latent_autoencoder_loss(
        model,
        images,
        kl_weight=kl_weight,
        multiscale_weight=multiscale_weight,
        detail_weight=detail_weight,
        scale_weights=scale_weights,
    )
    if not bool(torch.isfinite(losses.total)):
        raise RuntimeError("autoencoder loss is not finite")
    losses.total.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
    if not bool(torch.isfinite(norm)):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("autoencoder gradients are not finite")
    optimizer.step()
    return losses
