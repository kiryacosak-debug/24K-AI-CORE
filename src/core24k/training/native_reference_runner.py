"""Bounded native identity/pose training orchestration.

This composes the existing validated batch, guarded optimizer step and
held-out evaluator. It never fabricates data, checkpoints, signatures or
approval, and it does not mark the runtime conditioner ready.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Sequence

import torch

from core24k.conditioning.native_reference import NativeReferenceProjection
from core24k.training.native_reference import (
    NativeReferenceTrainingBatch,
    NativeReferenceTrainingLoss,
    train_native_reference_step,
)
from core24k.training.native_reference_evaluation import (
    NativeReferenceEvaluationReport,
    evaluate_native_reference,
)


@dataclass(frozen=True)
class NativeReferenceEpoch:
    epoch: int
    mean_loss: float
    mean_face_alignment: float
    mean_pose_alignment: float
    mean_pose_compactness: float


@dataclass(frozen=True)
class NativeReferenceTrainingRun:
    epochs_completed: int
    history: tuple[NativeReferenceEpoch, ...]
    evaluation: NativeReferenceEvaluationReport
    best_state_sha256: str
    checkpoint_created: bool
    runtime_ready: bool

    def to_dict(self) -> dict:
        return {
            "epochs_completed": self.epochs_completed,
            "history": [asdict(item) for item in self.history],
            "evaluation": self.evaluation.to_dict(),
            "best_state_sha256": self.best_state_sha256,
            "checkpoint_created": self.checkpoint_created,
            "runtime_ready": self.runtime_ready,
        }


def _state_digest(model: NativeReferenceProjection) -> str:
    import hashlib
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().to(device="cpu").contiguous().numpy().tobytes())
    return digest.hexdigest()


def train_native_reference(
    model: NativeReferenceProjection,
    optimizer: torch.optim.Optimizer,
    training_batches: Sequence[NativeReferenceTrainingBatch],
    held_out_batch: NativeReferenceTrainingBatch,
    *,
    training_dataset_id: str,
    evaluation_dataset_id: str,
    epochs: int,
    min_face_cosine_similarity: float,
    min_pose_cosine_similarity: float,
    min_pose_confidence_coverage: float,
    human_review_passed: bool = False,
    max_gradient_norm: float = 1.0,
    patience: int = 3,
) -> NativeReferenceTrainingRun:
    """Train in bounded epochs, restore best training-loss state, then evaluate."""
    if not isinstance(model, NativeReferenceProjection):
        raise TypeError("model must be NativeReferenceProjection")
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch optimizer")
    if not training_batches or len(training_batches) > 4096:
        raise ValueError("training requires 1..4096 validated batches")
    if not isinstance(held_out_batch, NativeReferenceTrainingBatch):
        raise TypeError("held_out_batch must be a validated batch")
    if (
        not isinstance(training_dataset_id, str) or not training_dataset_id.strip()
        or not isinstance(evaluation_dataset_id, str) or not evaluation_dataset_id.strip()
        or training_dataset_id == evaluation_dataset_id
    ):
        raise ValueError("training and held-out evaluation datasets must be distinct and non-empty")
    training_record_ids: set[str] = set()
    for batch in training_batches:
        if not isinstance(batch, NativeReferenceTrainingBatch):
            raise TypeError("all training batches must be validated NativeReferenceTrainingBatch values")
        if len(batch.record_ids) != len(set(batch.record_ids)):
            raise ValueError("training record IDs must be unique within each batch")
        training_record_ids.update(batch.record_ids)
    held_out_ids = set(held_out_batch.record_ids)
    if not held_out_ids or len(held_out_ids) != len(held_out_batch.record_ids):
        raise ValueError("held-out record IDs must be non-empty and unique")
    if training_record_ids.intersection(held_out_ids):
        raise PermissionError("held-out records overlap with training records")
    if type(epochs) is not int or not 1 <= epochs <= 1000:
        raise ValueError("epochs must be between 1 and 1000")
    if type(patience) is not int or not 1 <= patience <= epochs:
        raise ValueError("patience must be between 1 and epochs")
    if not math.isfinite(max_gradient_norm) or max_gradient_norm <= 0:
        raise ValueError("max_gradient_norm must be finite and positive")

    history: list[NativeReferenceEpoch] = []
    best_loss = float("inf")
    best_state = None
    best_digest = ""
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        totals = [0.0, 0.0, 0.0, 0.0]
        for batch in training_batches:
            if not isinstance(batch, NativeReferenceTrainingBatch):
                raise TypeError("all training batches must be validated NativeReferenceTrainingBatch values")
            loss: NativeReferenceTrainingLoss = train_native_reference_step(
                model, optimizer, batch, gradient_clip_norm=max_gradient_norm,
            )
            values = (
                loss.total, loss.face_alignment, loss.pose_alignment,
                loss.pose_compactness,
            )
            scalars = [float(value.detach().cpu().item()) for value in values]
            if any(not math.isfinite(value) for value in scalars):
                raise RuntimeError("native reference training emitted a non-finite metric")
            totals = [left + right for left, right in zip(totals, scalars)]
        means = [value / len(training_batches) for value in totals]
        history.append(NativeReferenceEpoch(epoch, *means))
        if means[0] < best_loss:
            best_loss = means[0]
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            best_digest = _state_digest(model)
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            break

    if best_state is None:
        raise RuntimeError("native reference training did not produce a valid state")
    model.load_state_dict(best_state, strict=True)
    evaluation = evaluate_native_reference(
        model, held_out_batch,
        training_dataset_id=training_dataset_id,
        evaluation_dataset_id=evaluation_dataset_id,
        min_face_cosine_similarity=min_face_cosine_similarity,
        min_pose_cosine_similarity=min_pose_cosine_similarity,
        min_pose_confidence_coverage=min_pose_confidence_coverage,
        human_review_passed=human_review_passed,
    )
    return NativeReferenceTrainingRun(
        epochs_completed=len(history),
        history=tuple(history),
        evaluation=evaluation,
        best_state_sha256=best_digest,
        checkpoint_created=False,
        runtime_ready=False,
    )
