"""Held-out action and value metrics for the native cognitive model."""
from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Iterable, Mapping
import torch
from torch import Tensor
from core24k.data.cognitive_experiences import ActionOntology
from core24k.models.cognitive_core import NativeCognitiveCore


@dataclass(frozen=True)
class CognitiveEvaluationMetrics:
    examples: int
    action_accuracy: float
    value_mae: float
    value_rmse: float
    per_action_accuracy: tuple[tuple[str, float, int], ...]


@torch.inference_mode()
def evaluate_cognitive_capabilities(model: NativeCognitiveCore,
                                    batches: Iterable[Mapping[str, Tensor]], *,
                                    ontology: ActionOntology,
                                    device: torch.device) -> CognitiveEvaluationMetrics:
    if not isinstance(ontology, ActionOntology):
        raise TypeError("ontology must be an ActionOntology")
    if ontology.size != model.num_actions:
        raise ValueError("action ontology size must match model.num_actions")
    was_training = model.training
    model.to(device)
    model.eval()
    examples = correct = 0
    absolute_error = squared_error = 0.0
    action_counts = [0] * ontology.size
    action_correct = [0] * ontology.size
    try:
        for batch in batches:
            if not {"input_ids", "action_targets", "value_targets"}.issubset(batch):
                raise ValueError("evaluation batch requires input_ids, action_targets, and value_targets")
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            visual_inputs = {
                target: batch[key].to(device)
                for key, target in {
                    "visual_image": "image", "visual_identity": "identity",
                    "visual_pose": "pose", "visual_depth": "depth", "visual_edit": "edit",
                }.items() if key in batch
            } or None
            action_targets = batch["action_targets"].to(device=device, dtype=torch.long)
            value_targets = batch["value_targets"].to(device=device, dtype=torch.float32)
            if action_targets.ndim != 1 or value_targets.ndim != 1:
                raise ValueError("action and value targets must have shape [batch]")
            if action_targets.shape != value_targets.shape or action_targets.shape[0] != input_ids.shape[0]:
                raise ValueError("target batch sizes must match input_ids")
            if not bool(torch.isfinite(value_targets).all()):
                raise ValueError("value targets must be finite")
            if bool(((action_targets < 0) | (action_targets >= ontology.size)).any()):
                raise ValueError("action target index is outside the ontology")
            output = model(input_ids, attention_mask=attention_mask, visual_inputs=visual_inputs)
            predictions = output.action_logits.argmax(dim=-1)
            errors = output.value - value_targets
            examples += int(input_ids.shape[0])
            correct += int((predictions == action_targets).sum().item())
            absolute_error += float(errors.abs().sum().item())
            squared_error += float(errors.square().sum().item())
            for index in range(ontology.size):
                selected = action_targets == index
                count = int(selected.sum().item())
                action_counts[index] += count
                action_correct[index] += int(((predictions == action_targets) & selected).sum().item())
    finally:
        model.train(was_training)
    if examples == 0:
        raise ValueError("evaluation loader produced no examples")
    per_action = tuple(
        (ontology.action(index), action_correct[index] / action_counts[index], action_counts[index])
        for index in range(ontology.size) if action_counts[index]
    )
    return CognitiveEvaluationMetrics(
        examples, correct / examples, absolute_error / examples,
        math.sqrt(squared_error / examples), per_action,
    )
