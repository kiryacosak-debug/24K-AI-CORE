"""Supervised language, value, action, visual alignment and memory objectives."""
from __future__ import annotations
from collections.abc import Mapping
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.optim import Optimizer
from ..models.cognitive_core import NativeCognitiveCore


def _visual_inputs(batch: Mapping[str, Tensor]) -> dict[str, Tensor] | None:
    branches = {
        "visual_image": "image", "visual_identity": "identity", "visual_pose": "pose",
        "visual_depth": "depth", "visual_edit": "edit",
    }
    selected = {target: batch[key] for key, target in branches.items() if key in batch}
    return selected or None


def cognitive_training_loss(model: NativeCognitiveCore, batch: Mapping[str, Tensor], *,
                            value_weight: float = 1.0, action_weight: float = 1.0,
                            alignment_weight: float = 0.0,
                            temporal_order_weight: float = 0.25) -> dict[str, Tensor]:
    if min(value_weight, action_weight, alignment_weight, temporal_order_weight) < 0:
        raise ValueError("loss weights must be non-negative")
    input_ids = batch["input_ids"]
    attention_mask = batch.get("attention_mask")
    output = model(
        input_ids, attention_mask=attention_mask, visual_inputs=_visual_inputs(batch),
        images=batch.get("visual_image"),
        video_clips=batch.get("video_clip"),
        memory_keys=batch.get("memory_keys"), memory_values=batch.get("memory_values"),
        memory_mask=batch.get("memory_mask"),
    )
    if input_ids.shape[1] < 2:
        raise ValueError("next-token training requires at least two tokens")
    targets = input_ids[:, 1:].clone()
    if attention_mask is not None:
        targets.masked_fill_(~attention_mask[:, 1:].to(dtype=torch.bool), -100)
    else:
        targets.masked_fill_(targets == model.pad_token_id, -100)
    if not bool((targets != -100).any()):
        raise ValueError("batch contains no valid next-token targets")
    language_loss = F.cross_entropy(
        output.token_logits[:, :-1, :].reshape(-1, model.vocab_size),
        targets.reshape(-1), ignore_index=-100,
    )
    value_targets = batch.get("value_targets")
    if value_targets is None:
        value_loss = language_loss.new_zeros(())
    else:
        value_targets = value_targets.to(device=output.value.device, dtype=output.value.dtype)
        if value_targets.shape != output.value.shape or not bool(torch.isfinite(value_targets).all()):
            raise ValueError("value_targets must be finite with shape [batch]")
        value_loss = F.mse_loss(output.value, value_targets)
    action_targets = batch.get("action_targets")
    if action_targets is None:
        action_loss = language_loss.new_zeros(())
    else:
        action_targets = action_targets.to(device=output.action_logits.device, dtype=torch.long)
        if action_targets.shape != output.value.shape:
            raise ValueError("action_targets must have shape [batch]")
        if bool(((action_targets < 0) | (action_targets >= model.num_actions)).any()):
            raise ValueError("action_targets contain an unknown action index")
        action_loss = F.cross_entropy(output.action_logits, action_targets)
    if output.alignment_logits is None:
        if alignment_weight > 0:
            raise ValueError("alignment loss requires paired visual inputs")
        alignment_loss = language_loss.new_zeros(())
    else:
        if output.alignment_logits.shape[0] < 2 and alignment_weight > 0:
            raise ValueError("contrastive alignment training requires batch size >= 2")
        labels = torch.arange(output.alignment_logits.shape[0], device=output.alignment_logits.device)
        alignment_loss = 0.5 * (
            F.cross_entropy(output.alignment_logits, labels)
            + F.cross_entropy(output.alignment_logits.transpose(0, 1), labels)
        )
    temporal_order_loss = language_loss.new_zeros(())
    next_state_loss = language_loss.new_zeros(())
    if output.video_frame_embeddings is not None:
        frames = output.video_frame_embeddings
        if frames.shape[1] < 2:
            raise ValueError("video temporal learning requires at least two frame embeddings")
        left, right = frames[:, :-1], frames[:, 1:]
        forward_pairs = torch.cat((left, right), dim=-1)
        reverse_pairs = torch.cat((right, left), dim=-1)
        pair_features = torch.cat((forward_pairs, reverse_pairs), dim=0)
        pair_labels = torch.cat((
            torch.ones(forward_pairs.shape[:2], dtype=torch.long, device=frames.device),
            torch.zeros(reverse_pairs.shape[:2], dtype=torch.long, device=frames.device),
        ), dim=0)
        temporal_logits = model.video_encoder.temporal_order_head(pair_features)
        predicted_next = output.predicted_video_next_states
        if predicted_next is None:
            raise RuntimeError("video transition predictor is missing from cognitive output")
        next_state_loss = F.smooth_l1_loss(predicted_next, frames[:, 1:].detach())
        temporal_order_loss = F.cross_entropy(
            temporal_logits.reshape(-1, 2), pair_labels.reshape(-1),
        )
    elif temporal_order_weight > 0 and batch.get("video_clip") is not None:
        raise RuntimeError("video clips were provided but the cognitive model returned no temporal features")
    total = (
        language_loss + value_weight * value_loss
        + action_weight * action_loss + alignment_weight * alignment_loss
        + temporal_order_weight * temporal_order_loss
        + 0.25 * next_state_loss
    )
    return {
        "loss": total, "language_loss": language_loss, "value_loss": value_loss,
        "action_loss": action_loss, "alignment_loss": alignment_loss,
        "temporal_order_loss": temporal_order_loss,
        "next_state_prediction_loss": next_state_loss,
    }


def train_cognitive_step(model: NativeCognitiveCore, batch: Mapping[str, Tensor], optimizer: Optimizer, *,
                         max_grad_norm: float = 1.0, value_weight: float = 1.0,
                         action_weight: float = 1.0, alignment_weight: float = 0.0,
                         temporal_order_weight: float = 0.25) -> dict[str, float]:
    if max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be positive")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    metrics = cognitive_training_loss(
        model, batch, value_weight=value_weight, action_weight=action_weight,
        alignment_weight=alignment_weight,
        temporal_order_weight=temporal_order_weight,
    )
    metrics["loss"].backward()
    nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()
    return {name: float(value.detach()) for name, value in metrics.items()}
