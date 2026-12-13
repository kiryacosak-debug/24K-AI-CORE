"""Training objective and optimizer step for the native 24K latent autoencoder."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from core24k.models.latent_autoencoder import NativeLatentAutoencoder


@dataclass(frozen=True)
class AutoencoderLoss:
    total: Tensor
    reconstruction: Tensor
    kl: Tensor


def latent_autoencoder_loss(
    model: NativeLatentAutoencoder, images: Tensor, *, kl_weight: float = 1e-6,
    sample: bool = True,
) -> AutoencoderLoss:
    if isinstance(kl_weight, bool) or not isinstance(kl_weight, (int, float)) or not torch.isfinite(torch.tensor(kl_weight)) or kl_weight < 0:
        raise ValueError("kl_weight must be finite and non-negative")
    output = model(images, sample=sample)
    reconstruction = torch.nn.functional.l1_loss(output.reconstruction.float(), images.float())
    mean = output.posterior_mean.float()
    logvar = output.posterior_logvar.float()
    kl = (-0.5 * (1 + logvar - mean.square() - logvar.exp())).mean()
    total = reconstruction + float(kl_weight) * kl
    return AutoencoderLoss(total, reconstruction, kl)


def train_latent_autoencoder_step(
    model: NativeLatentAutoencoder, optimizer: torch.optim.Optimizer, images: Tensor, *,
    kl_weight: float = 1e-6, gradient_clip_norm: float = 1.0,
) -> AutoencoderLoss:
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch optimizer")
    if not torch.isfinite(torch.tensor(gradient_clip_norm)) or gradient_clip_norm <= 0:
        raise ValueError("gradient_clip_norm must be finite and positive")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses = latent_autoencoder_loss(model, images, kl_weight=kl_weight)
    if not bool(torch.isfinite(losses.total)):
        raise RuntimeError("autoencoder loss is not finite")
    losses.total.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
    if not bool(torch.isfinite(norm)):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("autoencoder gradients are not finite")
    optimizer.step()
    return losses
