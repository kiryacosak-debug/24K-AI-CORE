"""Paired text-only versus visual-conditioned evaluation for the native cognitive core."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, Mapping
import torch
from torch import Tensor
from core24k.models.cognitive_core import NativeCognitiveCore

_BATCH_BRANCHES = {
    "visual_image": "image", "visual_identity": "identity",
    "visual_pose": "pose", "visual_depth": "depth", "visual_edit": "edit",
}


@dataclass(frozen=True)
class VisualModeMetrics:
    mode: str
    examples: int
    action_accuracy: float
    value_mae: float
    action_accuracy_delta_vs_text: float
    value_mae_delta_vs_text: float


@dataclass(frozen=True)
class VisualAblationReport:
    text_only: VisualModeMetrics
    all_modalities: VisualModeMetrics
    per_modality: tuple[VisualModeMetrics, ...]


@torch.inference_mode()
def evaluate_visual_ablation(
    model: NativeCognitiveCore, batches: Iterable[Mapping[str, Tensor]], *,
    device: torch.device,
) -> VisualAblationReport:
    """Compare identical examples with text-only, all visual, and each visual branch."""
    was_training = model.training
    model.to(device)
    model.eval()
    totals: dict[str, dict[str, float]] = {}
    branch_names: set[str] = set()
    examples = 0

    def add(mode: str, output, actions: Tensor, values: Tensor) -> None:
        row = totals.setdefault(mode, {"correct": 0.0, "absolute_error": 0.0})
        row["correct"] += float((output.action_logits.argmax(dim=-1) == actions).sum().item())
        row["absolute_error"] += float((output.value - values).abs().sum().item())

    try:
        for batch in batches:
            if not {"input_ids", "action_targets", "value_targets"}.issubset(batch):
                raise ValueError("ablation batch requires input_ids, action_targets, and value_targets")
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            actions = batch["action_targets"].to(device=device, dtype=torch.long)
            values = batch["value_targets"].to(device=device, dtype=torch.float32)
            if actions.ndim != 1 or values.shape != actions.shape or actions.shape[0] != input_ids.shape[0]:
                raise ValueError("action and value targets must have shape [batch]")
            if not bool(torch.isfinite(values).all()):
                raise ValueError("value targets must be finite")
            visual = {
                target: batch[key].to(device)
                for key, target in _BATCH_BRANCHES.items() if key in batch
            }
            if not visual:
                raise ValueError("visual ablation requires at least one visual branch")
            branch_names.update(visual)
            text_output = model(input_ids, attention_mask=attention_mask)
            add("text", text_output, actions, values)
            all_output = model(input_ids, attention_mask=attention_mask, visual_inputs=visual)
            add("all", all_output, actions, values)
            for name, tensor in visual.items():
                output = model(
                    input_ids, attention_mask=attention_mask,
                    visual_inputs={name: tensor},
                )
                add(name, output, actions, values)
            examples += int(input_ids.shape[0])
    finally:
        model.train(was_training)
    if examples == 0:
        raise ValueError("visual ablation loader produced no examples")

    def metric(mode: str, label: str, baseline: tuple[float, float] | None = None) -> VisualModeMetrics:
        values_ = totals[mode]
        accuracy = values_["correct"] / examples
        mae = values_["absolute_error"] / examples
        base_accuracy, base_mae = baseline if baseline is not None else (accuracy, mae)
        return VisualModeMetrics(
            label, examples, accuracy, mae,
            accuracy - base_accuracy, mae - base_mae,
        )

    text = metric("text", "text-only")
    baseline = (text.action_accuracy, text.value_mae)
    return VisualAblationReport(
        text_only=text,
        all_modalities=metric("all", "all-modalities", baseline),
        per_modality=tuple(
            metric(name, name, baseline) for name in sorted(branch_names)
        ),
    )
