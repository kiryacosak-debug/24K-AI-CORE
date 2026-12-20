"""Held-out identity/pose projection evaluation for native reference checkpoints.

This reports objective alignment only. Identity consistency, pose fidelity,
temporal ordering and cross-profile isolation still require separate review.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any

import torch
from torch.nn import functional as F

from core24k.conditioning.native_reference import NativeReferenceProjection
from core24k.training.native_reference import NativeReferenceTrainingBatch


@dataclass(frozen=True)
class NativeReferenceEvaluationReport:
    report_id: str
    training_dataset_id: str
    evaluation_dataset_id: str
    sample_count: int
    face_cosine_similarity: float
    pose_cosine_similarity: float
    pose_confidence_coverage: float
    min_face_cosine_similarity: float
    min_pose_cosine_similarity: float
    min_pose_confidence_coverage: float
    human_review_passed: bool
    quality_gate_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_native_reference(
    model: NativeReferenceProjection,
    batch: NativeReferenceTrainingBatch,
    *,
    training_dataset_id: str,
    evaluation_dataset_id: str,
    min_face_cosine_similarity: float,
    min_pose_cosine_similarity: float,
    min_pose_confidence_coverage: float,
    human_review_passed: bool,
) -> NativeReferenceEvaluationReport:
    """Evaluate held-out face/pose alignment without promoting the checkpoint."""
    if not isinstance(model, NativeReferenceProjection):
        raise TypeError("model must be NativeReferenceProjection")
    if not isinstance(batch, NativeReferenceTrainingBatch):
        raise TypeError("batch must be a validated NativeReferenceTrainingBatch")
    if (
        not isinstance(training_dataset_id, str) or not training_dataset_id.strip()
        or not isinstance(evaluation_dataset_id, str) or not evaluation_dataset_id.strip()
        or training_dataset_id == evaluation_dataset_id
    ):
        raise ValueError("training and held-out evaluation dataset IDs must be distinct and non-empty")
    limits = (
        min_face_cosine_similarity,
        min_pose_cosine_similarity,
        min_pose_confidence_coverage,
    )
    if any(
        not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1
        for v in limits
    ):
        raise ValueError("evaluation thresholds must be finite values in [0,1]")
    if type(human_review_passed) is not bool:
        raise TypeError("human_review_passed must be an explicit boolean")
    count = batch.face_embeddings.shape[0]
    if not 1 <= count <= 10000:
        raise ValueError("held-out reference batch must contain 1..10,000 records")
    if (
        batch.face_embeddings.shape != (count, 512)
        or batch.face_targets.shape != (count, model.config.context_dim)
        or batch.pose_keypoints.ndim != 3
        or batch.pose_keypoints.shape[0] != count
        or batch.pose_keypoints.shape[2] != 3
        or batch.pose_targets.shape != (count, model.config.context_dim)
        or len(batch.record_ids) != count
        or len(batch.consent_record_ids) != count
        or len(set(batch.record_ids)) != count
    ):
        raise ValueError("held-out native reference batch dimensions or record identities are invalid")
    tensors = (
        batch.face_embeddings, batch.face_targets,
        batch.pose_keypoints, batch.pose_targets,
    )
    if any(not isinstance(t, torch.Tensor) or not t.is_floating_point() or not bool(torch.isfinite(t).all()) for t in tensors):
        raise ValueError("held-out reference tensors must be finite floating tensors")
    if bool(torch.any((batch.pose_keypoints[..., :2] < 0) | (batch.pose_keypoints[..., :2] > 1))):
        raise ValueError("pose coordinates must be normalized to [0,1]")
    confidence = batch.pose_keypoints[..., 2:3]
    if bool(torch.any((confidence < 0) | (confidence > 1))):
        raise ValueError("pose confidence must be normalized to [0,1]")
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            face_input = batch.face_embeddings.to(device)
            face_target = batch.face_targets.to(device)
            pose_input = batch.pose_keypoints.to(device)
            pose_target = batch.pose_targets.to(device)
            face = model.face_projection(face_input) + model.face_role[:, 0]
            face_scores = F.cosine_similarity(face.float(), face_target.float(), dim=-1)
            weights = pose_input[..., 2:3].clamp(0, 1)
            denom = weights.sum(dim=1)
            pose_features = model.pose_projection(pose_input)
            pose = (pose_features * weights).sum(dim=1) / denom.clamp_min(1e-6)
            pose = pose + model.pose_role[:, 0]
            pose_scores = F.cosine_similarity(pose.float(), pose_target.float(), dim=-1)
            coverage = (weights.squeeze(-1) > 0).float().mean(dim=1)
            metrics = (
                float(face_scores.mean().cpu()),
                float(pose_scores.mean().cpu()),
                float(coverage.mean().cpu()),
            )
    finally:
        model.train(was_training)
    if any(not math.isfinite(v) for v in metrics):
        raise RuntimeError("native reference evaluation produced non-finite metrics")
    gate = (
        metrics[0] >= float(min_face_cosine_similarity)
        and metrics[1] >= float(min_pose_cosine_similarity)
        and metrics[2] >= float(min_pose_confidence_coverage)
        and human_review_passed
    )
    payload = {
        "schema": "24k-native-reference-evaluation-v1",
        "training_dataset_id": training_dataset_id,
        "evaluation_dataset_id": evaluation_dataset_id,
        "sample_count": count,
        "face_cosine_similarity": metrics[0],
        "pose_cosine_similarity": metrics[1],
        "pose_confidence_coverage": metrics[2],
        "min_face_cosine_similarity": float(min_face_cosine_similarity),
        "min_pose_cosine_similarity": float(min_pose_cosine_similarity),
        "min_pose_confidence_coverage": float(min_pose_confidence_coverage),
        "human_review_passed": human_review_passed,
        "quality_gate_passed": gate,
    }
    report_id = hashlib.sha256(json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()
    return NativeReferenceEvaluationReport(
        report_id=report_id,
        training_dataset_id=training_dataset_id,
        evaluation_dataset_id=evaluation_dataset_id,
        sample_count=count,
        face_cosine_similarity=metrics[0],
        pose_cosine_similarity=metrics[1],
        pose_confidence_coverage=metrics[2],
        min_face_cosine_similarity=float(min_face_cosine_similarity),
        min_pose_cosine_similarity=float(min_pose_cosine_similarity),
        min_pose_confidence_coverage=float(min_pose_confidence_coverage),
        human_review_passed=human_review_passed,
        quality_gate_passed=gate,
    )
