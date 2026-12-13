"""Epoch-based pretraining, held-out evaluation, and resumable checkpoints."""
from __future__ import annotations
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.optim import Optimizer
from ..models.cognitive_core import NativeCognitiveCore
from .cognition import cognitive_training_loss, train_cognitive_step, _visual_inputs


@dataclass(frozen=True)
class CognitiveTrainingConfig:
    epochs: int = 1
    max_grad_norm: float = 1.0
    language_weight: float = 1.0
    value_weight: float = 0.0
    action_weight: float = 0.0
    alignment_weight: float = 0.0
    cross_modal_alignment_weight: float = 0.1
    next_state_prediction_weight: float = 0.25
    memory_retrieval_weight: float = 0.1
    semantic_relation_weight: float = 0.2
    semantic_event_transition_weight: float = 0.2
    semantic_memory_retrieval_weight: float = 0.1
    action_outcome_prediction_weight: float = 0.1
    action_outcome_value_weight: float = 0.1
    action_outcome_policy_weight: float = 0.1
    action_outcome_baseline_weight: float = 0.1
    action_outcome_uncertainty_weight: float = 0.1
    action_utility_alignment_weight: float = 0.05
    action_confidence_calibration_weight: float = 0.1
    seed: int = 24

    def validate(self) -> None:
        if type(self.epochs) is not int or self.epochs < 1:
            raise ValueError("epochs must be a positive integer")
        if self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive")
        if min(
            self.language_weight, self.value_weight, self.action_weight,
            self.alignment_weight, self.cross_modal_alignment_weight,
            self.next_state_prediction_weight, self.memory_retrieval_weight,
            self.semantic_relation_weight, self.semantic_event_transition_weight,
            self.semantic_memory_retrieval_weight, self.action_outcome_prediction_weight,
            self.action_outcome_value_weight, self.action_outcome_policy_weight,
            self.action_outcome_baseline_weight, self.action_outcome_uncertainty_weight,
            self.action_utility_alignment_weight, self.action_confidence_calibration_weight,
        ) < 0:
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
              "cross_modal_alignment_loss": 0.0,
              "next_state_prediction_loss": 0.0,
              "memory_retrieval_loss": 0.0,
              "semantic_relation_loss": 0.0,
              "semantic_event_transition_loss": 0.0,
              "semantic_memory_retrieval_loss": 0.0,
              "semantic_grounding_loss": 0.0,
              "action_outcome_prediction_loss": 0.0,
              "action_outcome_value_loss": 0.0,
              "action_outcome_policy_loss": 0.0,
              "action_outcome_baseline_loss": 0.0,
              "action_outcome_uncertainty_loss": 0.0,
              "action_utility_alignment_loss": 0.0,
              "action_confidence_calibration_loss": 0.0,
              "action_outcome_advantage_mean": 0.0,
              "action_risk_aversion_mean": 0.0,
              "action_outcome_risk_adjustment_mean": 0.0,
              "decision_confidence_mean": 0.0,
              "decision_defer_rate": 0.0}
    count = 0
    for batch in batches:
        metrics = train_cognitive_step(
            model, _move_batch(batch, device), optimizer,
            max_grad_norm=config.max_grad_norm, language_weight=config.language_weight,
            value_weight=config.value_weight, action_weight=config.action_weight,
            alignment_weight=config.alignment_weight,
            next_state_prediction_weight=config.next_state_prediction_weight,
            cross_modal_alignment_weight=config.cross_modal_alignment_weight,
            memory_retrieval_weight=config.memory_retrieval_weight,
            semantic_relation_weight=config.semantic_relation_weight,
            semantic_event_transition_weight=config.semantic_event_transition_weight,
            semantic_memory_retrieval_weight=config.semantic_memory_retrieval_weight,
            action_outcome_prediction_weight=config.action_outcome_prediction_weight,
            action_outcome_value_weight=config.action_outcome_value_weight,
            action_outcome_policy_weight=config.action_outcome_policy_weight,
            action_outcome_baseline_weight=config.action_outcome_baseline_weight,
            action_outcome_uncertainty_weight=config.action_outcome_uncertainty_weight,
            action_utility_alignment_weight=config.action_utility_alignment_weight,
            action_confidence_calibration_weight=config.action_confidence_calibration_weight,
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
              "action_loss": 0.0, "alignment_loss": 0.0,
              "cross_modal_alignment_loss": 0.0,
              "next_state_prediction_loss": 0.0,
              "memory_retrieval_loss": 0.0,
              "semantic_relation_loss": 0.0,
              "semantic_event_transition_loss": 0.0,
              "semantic_memory_retrieval_loss": 0.0,
              "action_outcome_prediction_loss": 0.0,
              "action_outcome_value_loss": 0.0,
              "action_outcome_policy_loss": 0.0,
              "action_outcome_baseline_loss": 0.0,
              "action_outcome_uncertainty_loss": 0.0,
              "action_utility_alignment_loss": 0.0,
              "action_confidence_calibration_loss": 0.0,
              "action_outcome_advantage_mean": 0.0,
              "action_risk_aversion_mean": 0.0,
              "action_outcome_risk_adjustment_mean": 0.0,
              "decision_confidence_mean": 0.0,
              "decision_defer_rate": 0.0}
    count = 0
    try:
        for batch in batches:
            metrics = cognitive_training_loss(
                model, _move_batch(batch, device),
                language_weight=config.language_weight,
                value_weight=config.value_weight, action_weight=config.action_weight,
                alignment_weight=config.alignment_weight,
                next_state_prediction_weight=config.next_state_prediction_weight,
                cross_modal_alignment_weight=config.cross_modal_alignment_weight,
                memory_retrieval_weight=config.memory_retrieval_weight,
                semantic_relation_weight=config.semantic_relation_weight,
                semantic_event_transition_weight=config.semantic_event_transition_weight,
                semantic_memory_retrieval_weight=config.semantic_memory_retrieval_weight,
                action_outcome_prediction_weight=config.action_outcome_prediction_weight,
                action_outcome_value_weight=config.action_outcome_value_weight,
                action_outcome_policy_weight=config.action_outcome_policy_weight,
                action_outcome_baseline_weight=config.action_outcome_baseline_weight,
                action_outcome_uncertainty_weight=config.action_outcome_uncertainty_weight,
                action_utility_alignment_weight=config.action_utility_alignment_weight,
                action_confidence_calibration_weight=config.action_confidence_calibration_weight,
            )
            for name in totals:
                totals[name] += float(metrics[name])
            count += 1
    finally:
        model.train(was_training)
    if count == 0:
        raise ValueError("evaluation loader produced no batches")
    return {name: value / count for name, value in totals.items()} | {"batches": float(count)}



@torch.inference_mode()
def evaluate_example_difficulty(
    model: NativeCognitiveCore,
    batches: Iterable[Mapping[str, Tensor]],
    example_ids: tuple[str, ...],
    *,
    device: torch.device,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Score each train example from the fitted model without exposing its text.

    Each task loss is normalized by its batch mean before combination, so the
    score measures relative difficulty across language, action, value and video
    objectives instead of allowing one task's units to dominate.
    """
    if not example_ids or any(not isinstance(item, str) or not item for item in example_ids):
        raise ValueError("example_ids must contain non-empty stable IDs")
    model.to(device)
    was_training = model.training
    model.eval()
    scores: dict[str, list[float]] = {}
    component_scores: dict[str, dict[str, list[float]]] = {}
    try:
        for raw_batch in batches:
            batch = _move_batch(raw_batch, device)
            indices = batch.get("example_indices")
            if indices is None or indices.ndim != 1 or indices.shape[0] != batch["input_ids"].shape[0]:
                raise ValueError("difficulty evaluation requires one example index per row")
            output = model(
                batch["input_ids"], attention_mask=batch.get("attention_mask"),
                visual_inputs=_visual_inputs(batch), images=batch.get("visual_image"),
                video_clips=batch.get("video_clip"),
                memory_keys=batch.get("memory_keys"), memory_values=batch.get("memory_values"),
                memory_mask=batch.get("memory_mask"),
            )
            targets = batch["input_ids"][:, 1:].clone()
            mask = batch.get("attention_mask")
            if mask is not None:
                targets.masked_fill_(~mask[:, 1:].to(dtype=torch.bool), -100)
            else:
                targets.masked_fill_(targets == model.pad_token_id, -100)
            token_losses = F.cross_entropy(
                output.token_logits[:, :-1, :].transpose(1, 2), targets,
                ignore_index=-100, reduction="none",
            )
            valid = targets.ne(-100)
            components = {"language": token_losses.sum(dim=1) / valid.sum(dim=1).clamp_min(1)}
            if "action_targets" in batch:
                components["action"] = F.cross_entropy(
                    output.action_logits, batch["action_targets"].long(), reduction="none",
                )
            if "value_targets" in batch:
                components["value"] = (output.value - batch["value_targets"].to(output.value)).abs()
            if "action_targets" in batch and "action_outcome_value_targets" in batch:
                observed_mask = batch.get("action_outcome_value_mask")
                if observed_mask is None:
                    observed_mask = torch.ones_like(batch["action_targets"], dtype=torch.bool)
                else:
                    observed_mask = observed_mask.to(device=output.value.device, dtype=torch.bool)
                if bool(observed_mask.any()):
                    chosen_values = output.predicted_action_values.gather(
                        1, batch["action_targets"].long().unsqueeze(1),
                    ).squeeze(1)
                    observed_outcomes = batch["action_outcome_value_targets"].to(chosen_values)
                    components["action_outcome_value"] = (
                        chosen_values[observed_mask] - observed_outcomes[observed_mask]
                    ).abs()
                    # Temporal-difference residual: how far the actual outcome
                    # lies from the model's pre-action state-value prediction.
                    components["action_outcome_advantage"] = (
                        output.value.reshape(-1) - observed_outcomes
                    ).abs()[observed_mask]
                    chosen_uncertainties = output.predicted_action_uncertainties.gather(
                        1, batch["action_targets"].long().unsqueeze(1),
                    ).squeeze(1).clamp(min=1e-3, max=2.0)
                    standardized_residual = (
                        (observed_outcomes - chosen_values).abs()
                        / chosen_uncertainties
                    )
                    components["action_outcome_uncertainty"] = (
                        standardized_residual - 1.0
                    ).abs()[observed_mask]
                    chosen_log_probs = F.log_softmax(output.action_logits, dim=-1).gather(
                        1, batch["action_targets"].long().unsqueeze(1),
                    ).squeeze(1)
                    policy_error = (
                        -batch["action_outcome_value_targets"].to(chosen_log_probs)
                        * chosen_log_probs
                    ).abs()
                    components["action_outcome_policy"] = policy_error[observed_mask]
            if output.predicted_action_calibration is not None and batch.get("action_outcome_value_targets") is not None and batch.get("action_targets") is not None:
                outcome_mask = batch.get("action_outcome_value_mask")
                if outcome_mask is None:
                    outcome_mask = torch.ones_like(batch["action_outcome_value_targets"], dtype=torch.bool)
                else:
                    outcome_mask = outcome_mask.bool()
                if bool(outcome_mask.any()):
                    chosen_values = output.predicted_action_values.gather(
                        1, batch["action_targets"].long().unsqueeze(1),
                    ).squeeze(1)
                    chosen_confidence = output.predicted_action_calibration.gather(
                        1, batch["action_targets"].long().unsqueeze(1),
                    ).squeeze(1)
                    calibration_target = torch.exp(
                        -(batch["action_outcome_value_targets"].to(chosen_values) - chosen_values).abs()
                    )
                    components["action_confidence_calibration"] = (
                        chosen_confidence - calibration_target
                    ).abs()[outcome_mask]
            if output.predicted_action_utilities is not None:
                utility_targets = F.softmax(
                    output.predicted_action_utilities.detach() / 0.5, dim=-1,
                )
                utility_log_probs = F.log_softmax(output.action_logits, dim=-1)
                components["action_utility_alignment"] = -(
                    utility_targets * utility_log_probs
                ).sum(dim=-1)
            if output.predicted_video_next_states is not None and output.video_frame_embeddings is not None:
                components["video_transition"] = F.smooth_l1_loss(
                    output.predicted_video_next_states,
                    output.video_frame_embeddings[:, 1:].detach(),
                    reduction="none",
                ).mean(dim=(1, 2))
            normalized = []
            for component in components.values():
                scale = component.detach().mean().clamp_min(1e-8)
                normalized.append(component.detach() / scale)
            combined = torch.stack(normalized, dim=0).mean(dim=0)
            for row, (index, score) in enumerate(zip(indices.tolist(), combined.tolist())):
                if type(index) is not int or not 0 <= index < len(example_ids):
                    raise ValueError("batch contains an unknown example index")
                example_id = example_ids[index]
                scores.setdefault(example_id, []).append(float(score))
                target = component_scores.setdefault(example_id, {})
                for name, values in components.items():
                    target.setdefault(name, []).append(float(values[row].detach()))
    finally:
        model.train(was_training)
    if set(scores) != set(example_ids):
        missing = sorted(set(example_ids) - set(scores))
        raise ValueError(f"difficulty evaluation missed train examples: {missing[:3]}")
    difficulty = {key: sum(values) / len(values) for key, values in sorted(scores.items())}
    breakdown = {
        key: {name: sum(values) / len(values) for name, values in sorted(rows.items())}
        for key, rows in sorted(component_scores.items())
    }
    return difficulty, breakdown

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
