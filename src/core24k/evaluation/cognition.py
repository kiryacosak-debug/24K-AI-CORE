"""Task-facing metrics for measuring native cognitive model behavior."""
from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from ..models.cognitive_core import NativeCognitiveCore


@torch.inference_mode()
def evaluate_cognitive_batch(
    model: NativeCognitiveCore,
    batch: Mapping[str, Tensor],
) -> dict[str, float]:
    """Measure next-token quality and any supplied value/action targets.

    Language metrics are token-weighted within the batch and ignore padding.
    Auxiliary metrics are omitted unless the batch contains their labels.
    """
    if "input_ids" not in batch:
        raise ValueError("batch must contain input_ids")
    input_ids = batch["input_ids"]
    if not isinstance(input_ids, Tensor) or input_ids.ndim != 2 or input_ids.shape[1] < 2:
        raise ValueError("input_ids must be a tensor shaped [batch, sequence>=2]")
    attention_mask = batch.get("attention_mask")
    output = model(input_ids, attention_mask=attention_mask)
    targets = input_ids[:, 1:]
    if attention_mask is not None:
        valid = attention_mask[:, 1:].to(device=targets.device, dtype=torch.bool)
    else:
        valid = targets != model.pad_token_id
    valid = valid & (targets != model.pad_token_id)
    count = int(valid.sum().item())
    if count == 0:
        raise ValueError("batch contains no valid next-token targets")
    logits = output.token_logits[:, :-1, :]
    losses = F.cross_entropy(
        logits.reshape(-1, model.vocab_size),
        targets.reshape(-1),
        reduction="none",
    ).reshape_as(targets)
    token_loss = float(losses[valid].mean().item())
    predictions = logits.argmax(dim=-1)
    token_accuracy = float((predictions[valid] == targets[valid]).float().mean().item())
    metrics = {
        "token_count": float(count),
        "token_loss": token_loss,
        "token_accuracy": token_accuracy,
        "perplexity": math.exp(token_loss) if token_loss < 80 else float("inf"),
    }

    value_targets = batch.get("value_targets")
    if value_targets is not None:
        values = value_targets.to(device=output.value.device, dtype=output.value.dtype)
        if values.shape != output.value.shape or not bool(torch.isfinite(values).all()):
            raise ValueError("value_targets must be finite and shaped [batch]")
        metrics["value_mae"] = float(F.l1_loss(output.value, values).item())

    action_targets = batch.get("action_targets")
    if action_targets is not None:
        actions = action_targets.to(device=output.action_logits.device, dtype=torch.long)
        if actions.shape != output.value.shape or bool(
            ((actions < 0) | (actions >= model.num_actions)).any()
        ):
            raise ValueError("action_targets must contain valid indices shaped [batch]")
        metrics["action_accuracy"] = float(
            (output.action_logits.argmax(dim=-1) == actions).float().mean().item()
        )
    return metrics


def aggregate_cognitive_metrics(
    batch_metrics: list[Mapping[str, float]],
) -> dict[str, float]:
    """Aggregate token metrics by token count and auxiliary metrics by examples."""
    if not batch_metrics:
        raise ValueError("at least one batch metric record is required")
    total_tokens = sum(item.get("token_count", 0.0) for item in batch_metrics)
    if total_tokens <= 0:
        raise ValueError("metric records contain no valid tokens")
    token_loss = sum(
        item["token_loss"] * item["token_count"] for item in batch_metrics
    ) / total_tokens
    token_accuracy = sum(
        item["token_accuracy"] * item["token_count"] for item in batch_metrics
    ) / total_tokens
    result = {
        "token_count": total_tokens,
        "token_loss": token_loss,
        "token_accuracy": token_accuracy,
        "perplexity": math.exp(token_loss) if token_loss < 80 else float("inf"),
    }
    for key in ("value_mae", "action_accuracy"):
        available = [item[key] for item in batch_metrics if key in item]
        if available:
            result[key] = sum(available) / len(available)
    return result
