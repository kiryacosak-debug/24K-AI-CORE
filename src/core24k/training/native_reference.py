"""Supervised training objectives for the native identity/pose reference projection.

Training examples must be rights-cleared and paired with target context vectors
from the selected native model. This module creates no synthetic checkpoint and
does not claim that untrained projection weights are inference-ready.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from core24k.conditioning.native_reference import NativeReferenceProjection


@dataclass(frozen=True)
class NativeReferenceTrainingRecord:
    """One consented face/pose sample paired with native-context targets."""

    face_embedding: Tensor
    face_target: Tensor
    pose_keypoints: Tensor
    pose_target: Tensor
    record_id: str
    source: str
    license_id: str
    consent_record_id: str
    rights_verified: bool


@dataclass(frozen=True)
class NativeReferenceTrainingBatch:
    face_embeddings: Tensor
    face_targets: Tensor
    pose_keypoints: Tensor
    pose_targets: Tensor
    record_ids: tuple[str, ...]
    consent_record_ids: tuple[str, ...]


@dataclass(frozen=True)
class NativeReferenceTrainingLoss:
    total: Tensor
    face_alignment: Tensor
    pose_alignment: Tensor
    pose_compactness: Tensor


def prepare_native_reference_training_batch(
    records: Sequence[NativeReferenceTrainingRecord],
    *,
    model: NativeReferenceProjection,
    max_records: int = 64,
) -> NativeReferenceTrainingBatch:
    """Validate consent, dimensions, numeric bounds, and per-record provenance."""
    if not records or len(records) > max_records:
        raise ValueError("reference training batch must contain 1..max_records records")
    face_embeddings: list[Tensor] = []
    face_targets: list[Tensor] = []
    pose_keypoints: list[Tensor] = []
    pose_targets: list[Tensor] = []
    record_ids: list[str] = []
    consent_ids: list[str] = []
    seen: set[str] = set()
    keypoint_count: int | None = None
    for record in records:
        if record.rights_verified is not True:
            raise PermissionError("every reference record requires explicit rights verification")
        for value, name in (
            (record.record_id, "record_id"),
            (record.source, "source"),
            (record.license_id, "license_id"),
            (record.consent_record_id, "consent_record_id"),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"every reference record requires {name}")
        if record.record_id in seen:
            raise ValueError("reference record IDs must be unique within a batch")
        seen.add(record.record_id)
        face, face_target = record.face_embedding, record.face_target
        pose, pose_target = record.pose_keypoints, record.pose_target
        if face.shape != (512,) or not torch.is_floating_point(face):
            raise ValueError("face_embedding must be a floating [512] tensor")
        if face_target.shape != (model.config.context_dim,) or not torch.is_floating_point(face_target):
            raise ValueError("face_target must match the native context width")
        if pose.ndim != 2 or pose.shape[1] != 3 or not 1 <= pose.shape[0] <= 256:
            raise ValueError("pose_keypoints must have shape [1..256,3]")
        if not torch.is_floating_point(pose) or pose_target.shape != (model.config.context_dim,):
            raise ValueError("pose tensors must be floating and pose_target must match context width")
        if keypoint_count is None:
            keypoint_count = pose.shape[0]
        elif pose.shape[0] != keypoint_count:
            raise ValueError("pose keypoint count must be consistent within a batch")
        for tensor in (face, face_target, pose, pose_target):
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError("reference training tensors must be finite")
        if bool(torch.any((pose[:, :2] < 0) | (pose[:, :2] > 1))):
            raise ValueError("pose coordinates must be normalized to [0,1]")
        if bool(torch.any((pose[:, 2] < 0) | (pose[:, 2] > 1))):
            raise ValueError("pose confidence must be normalized to [0,1]")
        if not bool(pose[:, 2].sum() > 0):
            raise ValueError("pose sample must contain at least one confident keypoint")
        face_embeddings.append(face)
        face_targets.append(face_target)
        pose_keypoints.append(pose)
        pose_targets.append(pose_target)
        record_ids.append(record.record_id)
        consent_ids.append(record.consent_record_id)
    return NativeReferenceTrainingBatch(
        face_embeddings=torch.stack(face_embeddings),
        face_targets=torch.stack(face_targets),
        pose_keypoints=torch.stack(pose_keypoints),
        pose_targets=torch.stack(pose_targets),
        record_ids=tuple(record_ids),
        consent_record_ids=tuple(consent_ids),
    )


def native_reference_training_loss(
    model: NativeReferenceProjection,
    batch: NativeReferenceTrainingBatch,
    *,
    pose_compactness_weight: float = 0.05,
) -> NativeReferenceTrainingLoss:
    """Distill face/pose projections into the matching native context space."""
    if not 0 <= pose_compactness_weight <= 1:
        raise ValueError("pose_compactness_weight must be in [0,1]")
    face = model.face_projection(batch.face_embeddings)
    face = face + model.face_role[:, 0]
    confidence = batch.pose_keypoints[..., 2:3].clamp(0, 1)
    weights = confidence / confidence.sum(dim=1, keepdim=True).clamp_min(1e-6)
    pose_features = model.pose_projection(batch.pose_keypoints)
    pose_mean = (pose_features * weights).sum(dim=1) + model.pose_role[:, 0]
    pose_variance = ((pose_features - pose_mean.unsqueeze(1)).square() * weights).sum(dim=1)
    pose_compactness = pose_variance.mean()
    face_alignment = (1 - F.cosine_similarity(face.float(), batch.face_targets.float(), dim=-1)).mean()
    pose_alignment = (1 - F.cosine_similarity(pose_mean.float(), batch.pose_targets.float(), dim=-1)).mean()
    total = face_alignment + pose_alignment + pose_compactness_weight * pose_compactness
    if not bool(torch.isfinite(total)):
        raise RuntimeError("native reference training loss is non-finite")
    return NativeReferenceTrainingLoss(total, face_alignment, pose_alignment, pose_compactness)


def train_native_reference_step(
    model: NativeReferenceProjection,
    optimizer: torch.optim.Optimizer,
    batch: NativeReferenceTrainingBatch,
    *,
    gradient_clip_norm: float = 1.0,
    pose_compactness_weight: float = 0.05,
) -> NativeReferenceTrainingLoss:
    """Perform one guarded optimizer step; caller owns the approved dataset."""
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch optimizer")
    if not torch.isfinite(torch.tensor(gradient_clip_norm)) or gradient_clip_norm <= 0:
        raise ValueError("gradient_clip_norm must be finite and positive")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses = native_reference_training_loss(
        model, batch, pose_compactness_weight=pose_compactness_weight,
    )
    losses.total.backward()
    parameters = [p for p in model.parameters() if p.grad is not None]
    if not parameters or any(not bool(torch.isfinite(p.grad).all()) for p in parameters):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("native reference gradients are missing or non-finite")
    torch.nn.utils.clip_grad_norm_(parameters, gradient_clip_norm, error_if_nonfinite=True)
    optimizer.step()
    return losses
