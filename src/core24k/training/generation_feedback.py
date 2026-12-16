"""Supervised learning for the native generation self-correction controller."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import Tensor
import torch.nn.functional as F
from core24k.models.multimodal_system import NativeMultimodalSystem

@dataclass(frozen=True)
class GenerationFeedbackLoss:
    total: Tensor
    image: Tensor
    video: Tensor
    correction_norm: Tensor

def _feedback_objective(system: NativeMultimodalSystem, input_ids: Tensor, *,
        candidate_images: Tensor | None = None, target_images: Tensor | None = None,
        candidate_video: Tensor | None = None, target_video: Tensor | None = None,
        attention_mask: Tensor | None = None) -> GenerationFeedbackLoss:
    if (candidate_images is None) != (target_images is None):
        raise ValueError("candidate_images and target_images must be supplied together")
    if (candidate_video is None) != (target_video is None):
        raise ValueError("candidate_video and target_video must be supplied together")
    if candidate_images is None and candidate_video is None:
        raise ValueError("at least one candidate/target modality pair is required")
    text = system._text_state(input_ids, attention_mask)
    zero = text.sum() * 0.0
    image_loss = video_loss = zero
    norms = []
    if candidate_images is not None:
        if candidate_images.shape != target_images.shape or candidate_images.ndim != 4 or candidate_images.shape[1] != 3:
            raise ValueError("candidate and target images must share [B,3,H,W]")
        if candidate_images.shape[0] != input_ids.shape[0]:
            raise ValueError("image and text batch sizes must match")
        candidate_latent = system.image_generator.encode_images(candidate_images)
        with torch.no_grad():
            target_latent = system.image_generator.encode_images(target_images)
        visual = system.cognitive_core.vision_encoder(
            ((candidate_images.detach().float() + 1) * 0.5).clamp(0,1)).pooled
        predicted, gate = system.generation_feedback(text, visual)
        desired = (target_latent - candidate_latent).mean(dim=(-2,-1))
        image_loss = F.smooth_l1_loss(predicted * gate, desired.detach())
        norms.append((predicted * gate).float().norm(dim=-1).mean())
    if candidate_video is not None:
        if candidate_video.shape != target_video.shape or candidate_video.ndim != 5 or candidate_video.shape[2] != 3:
            raise ValueError("candidate and target clips must share [B,T,3,H,W]")
        if candidate_video.shape[0] != input_ids.shape[0]:
            raise ValueError("video and text batch sizes must match")
        candidate_latent = system.video_generator.encode_frames(candidate_video)
        with torch.no_grad():
            target_latent = system.video_generator.encode_frames(target_video)
        perceived = ((candidate_video.detach().float() + 1) * 0.5).clamp(0,1)
        temporal = system.cognitive_core.video_encoder(perceived.permute(0,2,1,3,4).contiguous())
        visual = temporal.frame_embeddings.mean(dim=1)
        predicted, gate = system.generation_feedback(text, visual)
        desired = (target_latent - candidate_latent).mean(dim=(-3,-2,-1))
        video_loss = F.smooth_l1_loss(predicted * gate, desired.detach())
        norms.append((predicted * gate).float().norm(dim=-1).mean())
    active = [loss for loss, present in ((image_loss, candidate_images is not None),
                                         (video_loss, candidate_video is not None)) if present]
    total = torch.stack(active).mean()
    correction_norm = torch.stack(norms).mean()
    return GenerationFeedbackLoss(total, image_loss, video_loss, correction_norm)

def train_generation_feedback_step(
    system: NativeMultimodalSystem, optimizer: torch.optim.Optimizer,
    input_ids: Tensor, *, candidate_images: Tensor | None = None,
    target_images: Tensor | None = None, candidate_video: Tensor | None = None,
    target_video: Tensor | None = None, attention_mask: Tensor | None = None,
    gradient_clip_norm: float = 1.0,
) -> GenerationFeedbackLoss:
    """Learn channel-wise latent corrections from candidate-versus-target experience.

    Candidates may be imperfect generated samples; targets are their paired,
    licensed reference images/clips. The controller learns correction direction
    from native text and visual perception, then can be used during refinement.
    """
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch optimizer")
    if not torch.isfinite(torch.tensor(gradient_clip_norm)) or gradient_clip_norm <= 0:
        raise ValueError("gradient_clip_norm must be finite and positive")
    system.train()
    optimizer.zero_grad(set_to_none=True)
    result = _feedback_objective(system, input_ids,
        candidate_images=candidate_images, target_images=target_images,
        candidate_video=candidate_video, target_video=target_video,
        attention_mask=attention_mask)
    if not bool(torch.isfinite(result.total)):
        raise RuntimeError("generation feedback loss is not finite")
    result.total.backward()
    parameters = [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
    if not parameters:
        raise RuntimeError("generation feedback produced no gradients")
    norm = torch.nn.utils.clip_grad_norm_(parameters, gradient_clip_norm)
    if not bool(torch.isfinite(norm)):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("generation feedback gradients are not finite")
    optimizer.step()
    return result
