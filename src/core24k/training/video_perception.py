"""Self-supervised native learning objectives for video perception."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from core24k.models.video_encoder import NativeVideoPerception

@dataclass(frozen=True)
class VideoPerceptionLoss:
    total: Tensor
    masked_reconstruction: Tensor
    temporal_order: Tensor

def video_perception_loss(model: NativeVideoPerception, clips: Tensor, *,
                          mask_ratio: float = 0.4,
                          order_weight: float = 0.25) -> VideoPerceptionLoss:
    """Learn tubelet appearance and temporal direction from unlabeled clips."""
    if not isinstance(model, NativeVideoPerception):
        raise TypeError("model must be NativeVideoPerception")
    if not torch.isfinite(torch.tensor(order_weight)) or order_weight < 0:
        raise ValueError("order_weight must be finite and non-negative")
    output = model(clips, mask_ratio=mask_ratio)
    targets = model.patchify(clips)
    if output.patch_predictions.shape != targets.shape:
        raise RuntimeError("video reconstruction shape does not match tubelet targets")
    selected = output.patch_mask
    if bool(selected.any()):
        reconstruction = F.mse_loss(output.patch_predictions[selected].float(), targets[selected].float())
    else:
        reconstruction = F.mse_loss(output.patch_predictions.float(), targets.float())
    frame = output.frame_embeddings
    if frame.shape[1] < 2:
        raise ValueError("temporal order learning requires at least two tubelets")
    left, right = frame[:, :-1], frame[:, 1:]
    forward = torch.cat((left, right), dim=-1)
    reverse = torch.cat((right, left), dim=-1)
    pairs = torch.cat((forward, reverse), dim=0)
    labels = torch.cat((
        torch.ones(forward.shape[:2], dtype=torch.long, device=clips.device),
        torch.zeros(reverse.shape[:2], dtype=torch.long, device=clips.device),
    ), dim=0)
    logits = model.temporal_order_head(pairs)
    order = F.cross_entropy(logits.reshape(-1, 2), labels.reshape(-1))
    total = reconstruction + order_weight * order
    return VideoPerceptionLoss(total, reconstruction, order)

def train_video_perception_step(model: NativeVideoPerception,
        optimizer: torch.optim.Optimizer, clips: Tensor, *,
        mask_ratio: float = 0.4, order_weight: float = 0.25,
        max_grad_norm: float = 1.0) -> VideoPerceptionLoss:
    """Run one finite-checked optimizer step over rights-cleared RGB clips."""
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch optimizer")
    if not torch.isfinite(torch.tensor(max_grad_norm)) or max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be finite and positive")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses = video_perception_loss(model, clips, mask_ratio=mask_ratio, order_weight=order_weight)
    if not bool(torch.isfinite(losses.total)):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("video perception loss is non-finite")
    losses.total.backward()
    parameters = [p for p in model.parameters() if p.grad is not None]
    if not parameters or any(not bool(torch.isfinite(p.grad).all()) for p in parameters):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("video perception gradients are missing or non-finite")
    torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm, error_if_nonfinite=True)
    optimizer.step()
    return losses
