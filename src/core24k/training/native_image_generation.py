"""Joint native text and visual-conditioned image-flow training path."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor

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
    train_autoencoder: bool = False,
    generator: torch.Generator | None = None,
) -> NativeImageTrainingResult:
    """Train prompt/visual understanding and image flow in one shared latent space."""
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError("images must have shape [batch,3,height,width]")
    if images.shape[0] != input_ids.shape[0]:
        raise ValueError("image and prompt batch sizes must match")
    if visual_inputs is not None:
        visual_inputs = {
            name: value.to(device=images.device) for name, value in visual_inputs.items()
        }
    if train_autoencoder:
        latents, _, _ = model.autoencoder.encode(images, sample=False)
    else:
        with torch.no_grad():
            latents, _, _ = model.autoencoder.encode(images, sample=False)
    text = model.encode_prompts(input_ids, attention_mask)
    flow_losses = image_flow_matching_loss(
        model.flow, latents, context=text.context_states,
        context_mask=text.attention_mask, visual_inputs=visual_inputs,
        generator=generator,
    )
    return NativeImageTrainingResult(flow_losses, tuple(latents.shape))


def train_native_image_step(
    model: NativeImageGenerator, optimizer: torch.optim.Optimizer,
    images: Tensor, input_ids: Tensor, *, attention_mask: Tensor | None = None,
    visual_inputs: Mapping[str, Tensor] | None = None,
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
        visual_inputs=visual_inputs, train_autoencoder=train_autoencoder,
        generator=generator,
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
