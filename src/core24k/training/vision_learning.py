"""Self-supervised and paired image-text learning for the native vision encoder."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from core24k.models.vision_encoder import NativeVisionEncoder


@dataclass(frozen=True)
class VisionLearningLoss:
    total: Tensor
    masked_patch_reconstruction: Tensor
    image_text_alignment: Tensor


def _masked_patch_indices(
    batch: int, count: int, ratio: float, *, device: torch.device,
    generator: torch.Generator | None,
) -> Tensor:
    masked_count = max(1, min(count - 1, int(round(count * ratio))))
    scores = torch.rand(batch, count, device=device, generator=generator)
    indices = scores.argsort(dim=1)[:, :masked_count]
    mask = torch.zeros(batch, count, device=device, dtype=torch.bool)
    return mask.scatter_(1, indices, True)


def symmetric_contrastive_loss(image_features: Tensor, text_features: Tensor,
                               temperature: float = 0.07) -> Tensor:
    """Symmetric in-batch InfoNCE; pairs must be aligned by row."""
    if image_features.ndim != 2 or text_features.ndim != 2:
        raise ValueError("image and text features must be rank-two")
    if image_features.shape != text_features.shape or image_features.shape[0] < 2:
        raise ValueError("paired feature tensors must have equal shape and batch size >= 2")
    if not 0 < temperature <= 1:
        raise ValueError("temperature must be in (0,1]")
    if not bool(torch.isfinite(image_features).all() and torch.isfinite(text_features).all()):
        raise ValueError("paired features must be finite")
    image = F.normalize(image_features.float(), dim=-1)
    text = F.normalize(text_features.float(), dim=-1)
    logits = image @ text.transpose(0, 1) / temperature
    labels = torch.arange(image.shape[0], device=image.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) * 0.5


def vision_learning_loss(
    model: NativeVisionEncoder,
    images: Tensor,
    *,
    text_features: Tensor | None = None,
    mask_ratio: float = 0.4,
    alignment_weight: float = 1.0,
    temperature: float = 0.07,
    generator: torch.Generator | None = None,
) -> VisionLearningLoss:
    """Learn image structure by masked-patch reconstruction and optional text pairing."""
    if not 0 < mask_ratio < 1:
        raise ValueError("mask_ratio must be in (0,1)")
    if not torch.isfinite(torch.tensor(alignment_weight)) or alignment_weight < 0:
        raise ValueError("alignment_weight must be finite and non-negative")
    batch, _, height, width = images.shape
    if batch < 1 or height % model.patch_size or width % model.patch_size:
        raise ValueError("images must contain a batch and align to the configured patch size")
    count = (height // model.patch_size) * (width // model.patch_size)
    if count < 2:
        raise ValueError("masked reconstruction requires at least two image patches")
    mask = _masked_patch_indices(
        batch, count, mask_ratio, device=images.device, generator=generator,
    )
    output = model(images, patch_mask=mask)
    target = model.patchify(images)
    reconstruction = model.reconstruct_patches(output)
    if reconstruction.shape != target.shape:
        raise RuntimeError("vision patch decoder output shape does not match RGB targets")
    squared = (reconstruction.float() - target.float()).square().mean(dim=-1)
    reconstruction_loss = (squared * mask.float()).sum() / mask.float().sum().clamp_min(1)
    alignment_loss = reconstruction_loss.new_zeros(())
    if text_features is not None:
        if alignment_weight <= 0:
            raise ValueError("text_features require a positive alignment_weight")
        if text_features.shape != output.pooled.shape:
            raise ValueError("text_features must match [batch, projection_dim]")
        alignment_loss = symmetric_contrastive_loss(
            output.pooled, text_features, temperature=temperature,
        )
    elif alignment_weight != 0:
        # Keep image-only pretraining explicit; no silent zero-weight text objective.
        alignment_weight = 0.0
    total = reconstruction_loss + alignment_weight * alignment_loss
    return VisionLearningLoss(total, reconstruction_loss, alignment_loss)


def train_vision_step(
    model: NativeVisionEncoder,
    optimizer: torch.optim.Optimizer,
    images: Tensor,
    *,
    text_features: Tensor | None = None,
    mask_ratio: float = 0.4,
    alignment_weight: float = 1.0,
    temperature: float = 0.07,
    gradient_clip_norm: float = 1.0,
    generator: torch.Generator | None = None,
) -> VisionLearningLoss:
    """Run one guarded optimizer step; caller owns data rights and batching."""
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch optimizer")
    if not torch.isfinite(torch.tensor(gradient_clip_norm)) or gradient_clip_norm <= 0:
        raise ValueError("gradient_clip_norm must be finite and positive")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses = vision_learning_loss(
        model, images, text_features=text_features, mask_ratio=mask_ratio,
        alignment_weight=alignment_weight, temperature=temperature,
        generator=generator,
    )
    if not bool(torch.isfinite(losses.total)):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("vision learning loss is non-finite")
    losses.total.backward()
    parameters = [parameter for parameter in model.parameters() if parameter.grad is not None]
    if not parameters or any(not bool(torch.isfinite(parameter.grad).all()) for parameter in parameters):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("vision gradients are missing or non-finite")
    torch.nn.utils.clip_grad_norm_(parameters, gradient_clip_norm, error_if_nonfinite=True)
    optimizer.step()
    return losses
