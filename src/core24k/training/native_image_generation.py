"""Joint native text, visual-conditioned, and masked-edit image-flow training."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor
import torch.nn.functional as F

from core24k.models.image_generator import NativeImageGenerator
from core24k.training.image_flow import ImageFlowLoss, image_flow_matching_loss


@dataclass(frozen=True)
class NativeImageTrainingResult:
    flow: ImageFlowLoss
    latent_shape: tuple[int, ...]


def native_image_training_loss(
    model: NativeImageGenerator, images: Tensor, input_ids: Tensor, *,
    attention_mask: Tensor | None = None,
    visual_inputs: Mapping[str, Tensor] | None = None,
    source_images: Tensor | None = None,
    preserve_mask: Tensor | None = None,
    preservation_weight: float = 0.0,
    train_autoencoder: bool = False,
    generator: torch.Generator | None = None,
) -> NativeImageTrainingResult:
    """Train prompt/visual understanding, flow synthesis, and edit preservation."""
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError("images must have shape [batch,3,height,width]")
    if images.shape[0] != input_ids.shape[0]:
        raise ValueError("image and prompt batch sizes must match")
    if (source_images is None) != (preserve_mask is None):
        raise ValueError("source_images and preserve_mask must be supplied together")
    if source_images is not None and source_images.shape != images.shape:
        raise ValueError("source_images must match target image shape")
    if visual_inputs is not None:
        visual_inputs = {name: value.to(device=images.device) for name, value in visual_inputs.items()}
    if train_autoencoder:
        latents, _, _ = model.autoencoder.encode(images, sample=False)
    else:
        with torch.no_grad():
            latents, _, _ = model.autoencoder.encode(images, sample=False)
    source_latents = None
    latent_preserve_mask = None
    if source_images is not None and preserve_mask is not None:
        with torch.no_grad():
            source_latents, _, _ = model.autoencoder.encode(source_images, sample=False)
        if preserve_mask.ndim != 4 or preserve_mask.shape[0] != images.shape[0]:
            raise ValueError("preserve_mask must have shape [B,1,H,W] or [B,3,H,W]")
        if preserve_mask.shape[1] not in (1, 3) or not torch.isfinite(preserve_mask).all():
            raise ValueError("preserve_mask must be finite with one or three channels")
        if torch.any((preserve_mask < 0) | (preserve_mask > 1)):
            raise ValueError("preserve_mask values must be in [0,1]")
        latent_preserve_mask = F.interpolate(
            preserve_mask.to(device=latents.device, dtype=latents.dtype),
            size=latents.shape[-2:], mode="area",
        )
        if latent_preserve_mask.shape[1] == 3:
            latent_preserve_mask = latent_preserve_mask.mean(dim=1, keepdim=True)
    text = model.encode_prompts(input_ids, attention_mask)
    flow_losses = image_flow_matching_loss(
        model.flow, latents, context=text.context_states,
        context_mask=text.attention_mask, visual_inputs=visual_inputs,
        source_latents=source_latents, preserve_mask=latent_preserve_mask,
        preservation_weight=preservation_weight, generator=generator,
    )
    return NativeImageTrainingResult(flow_losses, tuple(latents.shape))


def train_native_image_step(
    model: NativeImageGenerator, optimizer: torch.optim.Optimizer,
    images: Tensor, input_ids: Tensor, *, attention_mask: Tensor | None = None,
    visual_inputs: Mapping[str, Tensor] | None = None,
    source_images: Tensor | None = None, preserve_mask: Tensor | None = None,
    preservation_weight: float = 0.0,
    train_autoencoder: bool = False, gradient_clip_norm: float = 1.0,
    generator: torch.Generator | None = None,
) -> NativeImageTrainingResult:
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch optimizer")
    if not torch.isfinite(torch.tensor(gradient_clip_norm)) or gradient_clip_norm <= 0:
        raise ValueError("gradient_clip_norm must be finite and positive")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    result = native_image_training_loss(
        model, images, input_ids, attention_mask=attention_mask,
        visual_inputs=visual_inputs, source_images=source_images,
        preserve_mask=preserve_mask, preservation_weight=preservation_weight,
        train_autoencoder=train_autoencoder, generator=generator,
    )
    if not bool(torch.isfinite(result.flow.total)):
        raise RuntimeError("native image training loss is not finite")
    result.flow.total.backward()
    parameters = [p for p in model.parameters() if p.grad is not None]
    norm = torch.nn.utils.clip_grad_norm_(parameters, gradient_clip_norm)
    if not bool(torch.isfinite(norm)):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("native image training gradients are not finite")
    optimizer.step()
    return result
