"""Native cross-modal alignment objectives for a shared 24K representation space."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from core24k.models.multimodal_system import NativeMultimodalSystem

@dataclass(frozen=True)
class MultimodalAlignmentLoss:
    total: Tensor
    text_image: Tensor
    text_video: Tensor
    image_video: Tensor

def _symmetric_contrastive(left: Tensor, right: Tensor, temperature: float) -> Tensor:
    if left.ndim != 2 or right.shape != left.shape:
        raise ValueError("paired modality embeddings must share [batch,width] shape")
    if left.shape[0] < 2:
        raise ValueError("contrastive alignment requires at least two paired examples")
    logits = F.normalize(left, dim=-1) @ F.normalize(right, dim=-1).transpose(0, 1)
    logits = logits / temperature
    labels = torch.arange(left.shape[0], device=left.device)
    return 0.5 * (F.cross_entropy(logits, labels) +
                  F.cross_entropy(logits.transpose(0, 1), labels))

class NativeCrossModalAlignment(nn.Module):
    """Learn one aligned embedding space for language, images and video events."""
    architecture_id = "24k-native-cross-modal-alignment"
    architecture_revision = "1"

    def __init__(self, width: int, temperature: float = 0.07) -> None:
        super().__init__()
        if width <= 0 or not 0 < temperature <= 1:
            raise ValueError("width must be positive and temperature in (0,1]")
        self.temperature = float(temperature)
        self.shared_projection = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(),
            nn.Linear(width, width, bias=False))

    def forward(self, text: Tensor, image: Tensor | None = None,
                video: Tensor | None = None) -> MultimodalAlignmentLoss:
        if text.ndim != 2 or not bool(torch.isfinite(text).all()):
            raise ValueError("text embeddings must be finite [batch,width]")
        text_z = self.shared_projection(text)
        zero = text_z.sum() * 0.0
        image_loss = video_loss = image_video_loss = zero
        image_z = video_z = None
        if image is not None:
            if image.shape != text.shape or not bool(torch.isfinite(image).all()):
                raise ValueError("image embeddings must match text shape and be finite")
            image_z = self.shared_projection(image)
            image_loss = _symmetric_contrastive(text_z, image_z, self.temperature)
        if video is not None:
            if video.shape != text.shape or not bool(torch.isfinite(video).all()):
                raise ValueError("video embeddings must match text shape and be finite")
            video_z = self.shared_projection(video)
            video_loss = _symmetric_contrastive(text_z, video_z, self.temperature)
        if image_z is not None and video_z is not None:
            image_video_loss = _symmetric_contrastive(image_z, video_z, self.temperature)
        active = [loss for loss, enabled in (
            (image_loss, image is not None), (video_loss, video is not None),
            (image_video_loss, image is not None and video is not None)) if enabled]
        if not active:
            raise ValueError("at least one visual modality is required")
        return MultimodalAlignmentLoss(torch.stack(active).mean(),
                                       image_loss, video_loss, image_video_loss)

def multimodal_alignment_training_loss(
    system: NativeMultimodalSystem, input_ids: Tensor, *,
    images: Tensor | None = None, video_clips: Tensor | None = None,
    attention_mask: Tensor | None = None,
    alignment: NativeCrossModalAlignment,
) -> MultimodalAlignmentLoss:
    """Train paired text/image/video examples into one shared semantic space."""
    if images is None and video_clips is None:
        raise ValueError("images or video_clips must be supplied")
    text = system.text_encoder(input_ids, attention_mask)
    valid = text.attention_mask.to(text.context_states.dtype).unsqueeze(-1)
    text_pooled = (text.context_states * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
    image_pooled = video_pooled = None
    if images is not None:
        if images.shape[0] != input_ids.shape[0]:
            raise ValueError("image and text batch sizes must match")
        image_pooled = system.cognitive_core.vision_encoder(images).pooled
    if video_clips is not None:
        if video_clips.shape[0] != input_ids.shape[0]:
            raise ValueError("video and text batch sizes must match")
        video_out = system.cognitive_core.video_encoder(
            video_clips.permute(0,2,1,3,4).contiguous())
        video_pooled = video_out.frame_embeddings.mean(dim=1)
    return alignment(text_pooled, image_pooled, video_pooled)

def train_multimodal_alignment_step(
    system: NativeMultimodalSystem, alignment: NativeCrossModalAlignment,
    optimizer: torch.optim.Optimizer, input_ids: Tensor, *,
    images: Tensor | None = None, video_clips: Tensor | None = None,
    attention_mask: Tensor | None = None, gradient_clip_norm: float = 1.0,
) -> MultimodalAlignmentLoss:
    """Update text, vision, temporal perception and shared alignment together."""
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch optimizer")
    if gradient_clip_norm <= 0 or not torch.isfinite(torch.tensor(gradient_clip_norm)):
        raise ValueError("gradient_clip_norm must be finite and positive")
    system.train()
    alignment.train()
    optimizer.zero_grad(set_to_none=True)
    losses = multimodal_alignment_training_loss(system, input_ids,
        images=images, video_clips=video_clips, attention_mask=attention_mask,
        alignment=alignment)
    if not bool(torch.isfinite(losses.total)):
        raise RuntimeError("multimodal alignment loss is not finite")
    losses.total.backward()
    parameters = [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
    if not parameters:
        raise RuntimeError("multimodal alignment produced no gradients")
    norm = torch.nn.utils.clip_grad_norm_(parameters, gradient_clip_norm)
    if not bool(torch.isfinite(norm)):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("multimodal alignment gradients are not finite")
    optimizer.step()
    return losses
