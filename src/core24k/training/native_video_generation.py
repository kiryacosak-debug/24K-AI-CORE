"""Joint native text-conditioned video-flow training over shared 24K latents."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from core24k.models.video_generator import NativeVideoGenerator
from core24k.training.video_flow import VideoFlowLoss, video_flow_matching_loss
from core24k.training.video_data import NativeVideoTrainingBatch


@dataclass(frozen=True)
class NativeVideoTrainingResult:
    flow: VideoFlowLoss
    latent_shape: tuple[int, ...]


def native_video_training_loss(
    model: NativeVideoGenerator, clips: Tensor, input_ids: Tensor, *,
    attention_mask: Tensor | None = None, train_autoencoder: bool = False,
    temporal_weight: float = 0.1,
    identity_features: Tensor | None = None,
    pose_keypoints: Tensor | None = None,
    generator: torch.Generator | None = None,
) -> NativeVideoTrainingResult:
    """Encode RGB clips, condition on native text, and train temporal flow jointly."""
    if clips.ndim != 5 or clips.shape[2] != 3:
        raise ValueError("clips must have shape [batch,time,3,height,width]")
    if clips.shape[0] != input_ids.shape[0]:
        raise ValueError("clip and prompt batch sizes must match")
    if clips.shape[1] < 2:
        raise ValueError("video training requires at least two frames")
    if train_autoencoder:
        latents = model.encode_frames(clips)
    else:
        with torch.no_grad():
            latents = model.encode_frames(clips)
    text = model.encode_prompts(input_ids, attention_mask)
    losses = video_flow_matching_loss(
        model.video_flow, latents, text_context=text.context_states,
        text_mask=text.attention_mask, temporal_weight=temporal_weight,
        identity_features=identity_features, pose_keypoints=pose_keypoints,
        generator=generator,
    )
    return NativeVideoTrainingResult(losses, tuple(latents.shape))


def train_native_video_step(
    model: NativeVideoGenerator, optimizer: torch.optim.Optimizer,
    clips: Tensor, input_ids: Tensor, *, attention_mask: Tensor | None = None,
    train_autoencoder: bool = False, temporal_weight: float = 0.1,
    gradient_clip_norm: float = 1.0,
    identity_features: Tensor | None = None,
    pose_keypoints: Tensor | None = None,
    generator: torch.Generator | None = None,
) -> NativeVideoTrainingResult:
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch optimizer")
    if not torch.isfinite(torch.tensor(gradient_clip_norm)) or gradient_clip_norm <= 0:
        raise ValueError("gradient_clip_norm must be finite and positive")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    result = native_video_training_loss(
        model, clips, input_ids, attention_mask=attention_mask,
        train_autoencoder=train_autoencoder, temporal_weight=temporal_weight,
        identity_features=identity_features, pose_keypoints=pose_keypoints,
        generator=generator,
    )
    if not bool(torch.isfinite(result.flow.total)):
        raise RuntimeError("native video training loss is not finite")
    result.flow.total.backward()
    parameters = [p for p in model.parameters() if p.grad is not None]
    if not parameters:
        raise RuntimeError("native video training produced no gradients")
    norm = torch.nn.utils.clip_grad_norm_(
        parameters, gradient_clip_norm, error_if_nonfinite=True,
    )
    if not bool(torch.isfinite(norm)):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("native video training gradients are not finite")
    optimizer.step()
    return result



@dataclass(frozen=True)
class NativeVideoBatchStep:
    training: NativeVideoTrainingResult
    record_count: int
    consent_record_ids: tuple[str, ...]
    mean_identity_consistency: float | None


def train_native_video_batch(
    model: NativeVideoGenerator, optimizer: torch.optim.Optimizer,
    batch: NativeVideoTrainingBatch, *, train_autoencoder: bool = False,
    temporal_weight: float = 0.1, gradient_clip_norm: float = 1.0,
    generator: torch.Generator | None = None,
) -> NativeVideoBatchStep:
    """Train one validated sequence batch and report measured identity stability.

    Identity stability is computed only when per-frame embeddings from an
    explicitly supplied evaluator are present. It is a dataset/evaluation
    metric, not a claim that the generator itself has passed identity QA.
    """
    result = train_native_video_step(
        model, optimizer, batch.frames, batch.input_ids,
        attention_mask=batch.attention_mask,
        train_autoencoder=train_autoencoder,
        temporal_weight=temporal_weight,
        gradient_clip_norm=gradient_clip_norm,
        identity_features=batch.identity_features,
        pose_keypoints=batch.pose_keypoints,
        generator=generator,
    )
    consistency = None
    if batch.identity_frame_features is not None:
        features = torch.nn.functional.normalize(
            batch.identity_frame_features.float(), dim=-1,
        )
        adjacent = (features[:, 1:] * features[:, :-1]).sum(dim=-1)
        consistency = float(adjacent.mean().detach().cpu())
    return NativeVideoBatchStep(
        training=result, record_count=batch.frames.shape[0],
        consent_record_ids=batch.consent_record_ids,
        mean_identity_consistency=consistency,
    )
