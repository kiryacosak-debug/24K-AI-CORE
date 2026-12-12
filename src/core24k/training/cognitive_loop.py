"""Epoch-based pretraining, held-out evaluation, and resumable checkpoints."""
from __future__ import annotations
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping
import torch
from torch import Tensor
from torch.optim import Optimizer
from ..models.cognitive_core import NativeCognitiveCore
from .cognition import cognitive_training_loss, train_cognitive_step


@dataclass(frozen=True)
class CognitiveTrainingConfig:
    epochs: int = 1
    max_grad_norm: float = 1.0
    value_weight: float = 0.0
    action_weight: float = 0.0
    alignment_weight: float = 0.0
    next_state_prediction_weight: float = 0.25
    seed: int = 24

    def validate(self) -> None:
        if type(self.epochs) is not int or self.epochs < 1:
            raise ValueError("epochs must be a positive integer")
        if self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive")
        if min(self.value_weight, self.action_weight, self.alignment_weight, self.next_state_prediction_weight) < 0:
            raise ValueError("auxiliary loss weights must be non-negative")
        if self.next_state_prediction_weight > 2.0:
            raise ValueError("next_state_prediction_weight must be <= 2.0")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")


def _architecture_signature(model: NativeCognitiveCore) -> dict[str, Any]:
    return {
        "architecture_id": model.architecture_id,
        "architecture_revision": model.architecture_revision,
        "vocab_size": model.vocab_size, "width": model.width,
        "depth": len(model.layers.layers),
        "heads": model.layers.layers[0].self_attn.num_heads,
        "max_sequence_length": model.max_sequence_length,
        "num_actions": model.num_actions, "pad_token_id": model.pad_token_id,
        "visual_input_dims": dict(model.visual_input_dims),
        "visual_config": dict(model.visual_config),
    }


def _move_batch(batch: Mapping[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    moved: dict[str, Tensor] = {}
    for key, value in batch.items():
        if not isinstance(value, Tensor):
            raise TypeError(f"batch field {key!r} must be a torch.Tensor")
        moved[key] = value.to(device)
    if "input_ids" not in moved:
        raise ValueError("batch must contain input_ids")
    return moved


def train_cognitive_epoch(model: NativeCognitiveCore, batches: Iterable[Mapping[str, Tensor]],
                          optimizer: Optimizer, *, device: torch.device,
                          config: CognitiveTrainingConfig = CognitiveTrainingConfig()) -> dict[str, float]:
    config.validate()
    model.to(device)
    totals = {"loss": 0.0, "language_loss": 0.0, "value_loss": 0.0,
              "action_loss": 0.0, "alignment_loss": 0.0,
              "next_state_prediction_loss": 0.0}
    count = 0
    for batch in batches:
        metrics = train_cognitive_step(
            model, _move_batch(batch, device), optimizer,
            max_grad_norm=config.max_grad_norm, value_weight=config.value_weight,
            action_weight=config.action_weight, alignment_weight=config.alignment_weight,
            next_state_prediction_weight=config.next_state_prediction_weight,
        )
        for name in totals:
            totals[name] += metrics[name]
        count += 1
    if count == 0:
        raise ValueError("training loader produced no batches")
    return {name: value / count for name, value in totals.items()} | {"batches": float(count)}


@torch.inference_mode()
def evaluate_cognitive(model: NativeCognitiveCore, batches: Iterable[Mapping[str, Tensor]], *,
                       device: torch.device,
                       config: CognitiveTrainingConfig = CognitiveTrainingConfig()) -> dict[str, float]:
    config.validate()
    model.to(device)
    was_training = model.training
    model.eval()
    totals = {"loss": 0.0, "language_loss": 0.0, "value_loss": 0.0,
              "action_loss": 0.0, "alignment_loss": 0.0}
    count = 0
    try:
        for batch in batches:
            metrics = cognitive_training_loss(
                model, _move_batch(batch, device),
                value_weight=config.value_weight, action_weight=config.action_weight,
                alignment_weight=config.alignment_weight,
                next_state_prediction_weight=config.next_state_prediction_weight,
            )
            for name in totals:
                totals[name] += float(metrics[name])
            count += 1
    finally:
        model.train(was_training)
    if count == 0:
        raise ValueError("evaluation loader produced no batches")
    return {name: value / count for name, value in totals.items()} | {"batches": float(count)}


def save_cognitive_checkpoint(path: str | Path, *, model: NativeCognitiveCore,
                              optimizer: Optimizer, epoch: int, global_step: int,
                              config: CognitiveTrainingConfig,
                              validation_loss: float | None = None) -> None:
    if type(epoch) is not int or epoch < 0 or type(global_step) is not int or global_step < 0:
        raise ValueError("epoch and global_step must be non-negative integers")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    payload: dict[str, Any] = {
        "format": "24k-native-cognitive-checkpoint-v1",
        "architecture_id": model.architecture_id,
        "architecture_revision": model.architecture_revision,
        "architecture_config": _architecture_signature(model),
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "epoch": epoch, "global_step": global_step,
        "config": asdict(config), "validation_loss": validation_loss,
    }
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_cognitive_checkpoint(path: str | Path, *, model: NativeCognitiveCore,
                              optimizer: Optimizer) -> tuple[int, int, float | None]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != "24k-native-cognitive-checkpoint-v1":
        raise ValueError("unsupported cognitive checkpoint format")
    if payload.get("architecture_id") != model.architecture_id:
        raise ValueError("checkpoint architecture ID mismatch")
    if payload.get("architecture_revision") != model.architecture_revision:
        raise ValueError("checkpoint architecture revision mismatch")
    if payload.get("architecture_config") != _architecture_signature(model):
        raise ValueError("checkpoint architecture configuration mismatch")
    model.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    epoch, global_step = payload.get("epoch"), payload.get("global_step")
    if type(epoch) is not int or epoch < 0 or type(global_step) is not int or global_step < 0:
        raise ValueError("checkpoint counters are invalid")
    validation_loss = payload.get("validation_loss")
    if validation_loss is not None and (
        not isinstance(validation_loss, (int, float))
        or not bool(torch.isfinite(torch.tensor(validation_loss)))
    ):
        raise ValueError("checkpoint validation loss is invalid")
    return epoch, global_step, None if validation_loss is None else float(validation_loss)


def fit_cognitive_core(model: NativeCognitiveCore, train_batches: Iterable[Mapping[str, Tensor]],
                       validation_batches: Iterable[Mapping[str, Tensor]], optimizer: Optimizer, *,
                       device: torch.device,
                       config: CognitiveTrainingConfig = CognitiveTrainingConfig(),
                       checkpoint_path: str | Path) -> list[dict[str, float]]:
    config.validate()
    if config.epochs > 1:
        if iter(train_batches) is train_batches:
            raise ValueError("multi-epoch training requires a re-iterable training loader")
        if iter(validation_batches) is validation_batches:
            raise ValueError("multi-epoch evaluation requires a re-iterable validation loader")
    torch.manual_seed(config.seed)
    history: list[dict[str, float]] = []
    best_validation = float("inf")
    global_step = 0
    for epoch in range(config.epochs):
        train_metrics = train_cognitive_epoch(model, train_batches, optimizer, device=device, config=config)
        validation_metrics = evaluate_cognitive(model, validation_batches, device=device, config=config)
        global_step += int(train_metrics["batches"])
        record = {f"train_{key}": value for key, value in train_metrics.items()}
        record.update({f"validation_{key}": value for key, value in validation_metrics.items()})
        record["epoch"] = float(epoch + 1)
        history.append(record)
        if validation_metrics["loss"] < best_validation:
            best_validation = validation_metrics["loss"]
            save_cognitive_checkpoint(
                checkpoint_path, model=model, optimizer=optimizer, epoch=epoch + 1,
                global_step=global_step, config=config, validation_loss=best_validation,
            )
    # Restore the best validation checkpoint, not merely the final epoch.
    if not history:
        raise RuntimeError("training completed without a checkpoint candidate")
    load_cognitive_checkpoint(checkpoint_path, model=model, optimizer=optimizer)
    return history
