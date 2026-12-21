"""Bounded native dense-retrieval and reranker training orchestration.

The runner composes rights-validated batches and guarded optimizer steps. It
keeps the best in-memory state, rejects train/evaluation record overlap, and
never writes or promotes a checkpoint. Independent held-out ranking evaluation
runs only after an operator has promoted a checkpoint with a signed report.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
from typing import Sequence

import torch

from core24k.memory.native_retrieval_models import (
    DenseContrastiveBatch,
    NativeMemoryReranker,
    RerankerTrainingBatch,
    train_dense_encoder_step,
    train_reranker_step,
)
from core24k.models.text_encoder import NativeTextEncoder


@dataclass(frozen=True)
class NativeRetrievalEpoch:
    epoch: int
    dense_mean_loss: float
    reranker_mean_loss: float | None


@dataclass(frozen=True)
class NativeRetrievalTrainingRun:
    epochs_completed: int
    history: tuple[NativeRetrievalEpoch, ...]
    dense_state_sha256: str
    reranker_state_sha256: str | None
    checkpoint_created: bool
    runtime_ready: bool

    def to_dict(self) -> dict:
        return {
            "epochs_completed": self.epochs_completed,
            "history": [asdict(item) for item in self.history],
            "dense_state_sha256": self.dense_state_sha256,
            "reranker_state_sha256": self.reranker_state_sha256,
            "checkpoint_created": self.checkpoint_created,
            "runtime_ready": self.runtime_ready,
        }


def _state_digest(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().to(device="cpu").contiguous().numpy().tobytes())
    return digest.hexdigest()


def _validate_batches(
    batches: Sequence[object], expected_type: type, label: str,
) -> set[str]:
    if not isinstance(batches, Sequence) or not 1 <= len(batches) <= 4096:
        raise ValueError(f"{label} requires 1..4096 validated batches")
    identifiers: set[str] = set()
    for batch in batches:
        if not isinstance(batch, expected_type):
            raise TypeError(f"{label} contains an unvalidated batch")
        record_ids = batch.record_ids
        if not record_ids or len(record_ids) != len(set(record_ids)):
            raise ValueError(f"{label} record IDs must be non-empty and unique per batch")
        if identifiers.intersection(record_ids):
            raise ValueError(f"{label} record IDs must be unique across batches")
        identifiers.update(record_ids)
    return identifiers


def train_native_retrieval(
    dense_model: NativeTextEncoder,
    dense_optimizer: torch.optim.Optimizer,
    dense_training_batches: Sequence[DenseContrastiveBatch],
    *,
    training_dataset_id: str,
    evaluation_dataset_id: str,
    held_out_record_ids: Sequence[str],
    epochs: int,
    reranker_model: NativeMemoryReranker | None = None,
    reranker_optimizer: torch.optim.Optimizer | None = None,
    reranker_training_batches: Sequence[RerankerTrainingBatch] | None = None,
    max_gradient_norm: float = 1.0,
    patience: int = 3,
) -> NativeRetrievalTrainingRun:
    """Train native retrieval modules without fabricating deployment readiness."""
    if not isinstance(dense_model, NativeTextEncoder):
        raise TypeError("dense_model must be NativeTextEncoder")
    if not isinstance(dense_optimizer, torch.optim.Optimizer):
        raise TypeError("dense_optimizer must be a torch optimizer")
    if (
        not isinstance(training_dataset_id, str) or not training_dataset_id.strip()
        or not isinstance(evaluation_dataset_id, str) or not evaluation_dataset_id.strip()
        or training_dataset_id == evaluation_dataset_id
    ):
        raise ValueError("training and evaluation dataset IDs must be distinct and non-empty")
    if type(epochs) is not int or not 1 <= epochs <= 1000:
        raise ValueError("epochs must be between 1 and 1000")
    if type(patience) is not int or not 1 <= patience <= epochs:
        raise ValueError("patience must be between 1 and epochs")
    if isinstance(max_gradient_norm, bool) or not isinstance(max_gradient_norm, (int, float)) or not math.isfinite(float(max_gradient_norm)) or max_gradient_norm <= 0:
        raise ValueError("max_gradient_norm must be finite and positive")

    dense_ids = _validate_batches(
        dense_training_batches, DenseContrastiveBatch, "dense training",
    )
    if isinstance(held_out_record_ids, (str, bytes)) or not isinstance(held_out_record_ids, Sequence) or not held_out_record_ids:
        raise ValueError("held_out_record_ids must be a non-empty sequence")
    held_out = tuple(held_out_record_ids)
    if any(not isinstance(value, str) or not value.strip() for value in held_out):
        raise ValueError("held-out record IDs must be non-empty strings")
    if len(held_out) != len(set(held_out)):
        raise ValueError("held-out record IDs must be unique")
    if dense_ids.intersection(held_out):
        raise PermissionError("held-out retrieval records overlap with dense training records")

    has_reranker = reranker_model is not None or reranker_optimizer is not None or reranker_training_batches is not None
    reranker_ids: set[str] = set()
    if has_reranker:
        if not isinstance(reranker_model, NativeMemoryReranker):
            raise TypeError("reranker_model must be NativeMemoryReranker")
        if not isinstance(reranker_optimizer, torch.optim.Optimizer):
            raise TypeError("reranker_optimizer must be a torch optimizer")
        reranker_ids = _validate_batches(
            reranker_training_batches or (), RerankerTrainingBatch, "reranker training",
        )
        if reranker_ids.intersection(held_out):
            raise PermissionError("held-out retrieval records overlap with reranker training records")
        if dense_ids.intersection(reranker_ids):
            raise PermissionError("dense and reranker training records must be disjoint")

        dense_parameter_ids = {id(parameter) for parameter in dense_model.parameters()}
        dense_optimizer_ids = {
            id(parameter)
            for group in dense_optimizer.param_groups
            for parameter in group["params"]
        }
        if not dense_optimizer_ids or not dense_optimizer_ids.issubset(dense_parameter_ids):
            raise ValueError("dense optimizer must contain only dense encoder parameters")
        if has_reranker:
            reranker_parameter_ids = {id(parameter) for parameter in reranker_model.parameters()}
            reranker_optimizer_ids = {
                id(parameter)
                for group in reranker_optimizer.param_groups
                for parameter in group["params"]
            }
            if not reranker_optimizer_ids or not reranker_optimizer_ids.issubset(reranker_parameter_ids):
                raise ValueError("reranker optimizer must contain only reranker parameters")
            if dense_parameter_ids.intersection(reranker_parameter_ids):
                raise ValueError("dense encoder and reranker must not share trainable parameters in one run")

    history: list[NativeRetrievalEpoch] = []
    best_loss = float("inf")
    best_dense_state = None
    best_reranker_state = None
    best_dense_digest = ""
    best_reranker_digest = None
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        dense_losses = []
        for batch in dense_training_batches:
            loss = train_dense_encoder_step(
                dense_model, dense_optimizer, batch,
                gradient_clip_norm=float(max_gradient_norm),
            )
            value = float(loss.detach().cpu().item())
            if not math.isfinite(value):
                raise RuntimeError("dense retrieval training emitted a non-finite loss")
            dense_losses.append(value)

        reranker_losses = []
        if has_reranker:
            for batch in reranker_training_batches or ():
                loss = train_reranker_step(
                    reranker_model, reranker_optimizer, batch,
                    gradient_clip_norm=float(max_gradient_norm),
                )
                value = float(loss.detach().cpu().item())
                if not math.isfinite(value):
                    raise RuntimeError("reranker training emitted a non-finite loss")
                reranker_losses.append(value)

        dense_mean = sum(dense_losses) / len(dense_losses)
        reranker_mean = (
            sum(reranker_losses) / len(reranker_losses) if reranker_losses else None
        )
        combined = dense_mean + (reranker_mean or 0.0)
        history.append(NativeRetrievalEpoch(epoch, dense_mean, reranker_mean))
        if combined < best_loss:
            best_loss = combined
            best_dense_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in dense_model.state_dict().items()
            }
            best_dense_digest = _state_digest(dense_model)
            if has_reranker:
                best_reranker_state = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in reranker_model.state_dict().items()
                }
                best_reranker_digest = _state_digest(reranker_model)
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            break

    if best_dense_state is None:
        raise RuntimeError("native retrieval training did not produce a valid state")
    dense_model.load_state_dict(best_dense_state, strict=True)
    if has_reranker and best_reranker_state is not None:
        reranker_model.load_state_dict(best_reranker_state, strict=True)

    return NativeRetrievalTrainingRun(
        epochs_completed=len(history),
        history=tuple(history),
        dense_state_sha256=best_dense_digest,
        reranker_state_sha256=best_reranker_digest,
        checkpoint_created=False,
        runtime_ready=False,
    )
