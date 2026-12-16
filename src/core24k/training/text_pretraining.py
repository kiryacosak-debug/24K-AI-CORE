"""Native causal language pretraining for the 24K text backbone."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from core24k.models.text_encoder import NativeTextEncoder


@dataclass(frozen=True)
class TextPretrainingLoss:
    total: Tensor
    token_accuracy: Tensor
    supervised_tokens: int


def causal_text_loss(
    model: NativeTextEncoder, input_ids: Tensor, attention_mask: Tensor | None = None,
    *, label_smoothing: float = 0.0,
) -> TextPretrainingLoss:
    """Predict each next token; padding and future tokens never contribute to loss."""
    if not 0 <= label_smoothing < 1:
        raise ValueError("label_smoothing must be in [0,1)")
    if input_ids.ndim != 2 or input_ids.shape[1] < 2:
        raise ValueError("input_ids must contain at least two tokens per batch")
    if attention_mask is None:
        attention_mask = input_ids.ne(model.pad_token_id)
    if attention_mask.shape != input_ids.shape:
        raise ValueError("attention_mask must match input_ids")
    inputs = input_ids[:, :-1]
    targets = input_ids[:, 1:]
    input_mask = attention_mask[:, :-1]
    target_mask = attention_mask[:, 1:].to(dtype=torch.bool) & targets.ne(model.pad_token_id)
    if not bool(target_mask.any()):
        raise ValueError("batch contains no supervised next-token targets")
    output = model(inputs, input_mask)
    logits = output.logits.float()
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, model.vocab_size), targets.reshape(-1),
        ignore_index=model.pad_token_id, label_smoothing=label_smoothing,
    )
    predictions = logits.argmax(dim=-1)
    accuracy = ((predictions == targets) & target_mask).sum().float() / target_mask.sum()
    return TextPretrainingLoss(loss, accuracy, int(target_mask.sum().item()))


def train_text_step(
    model: NativeTextEncoder, optimizer: torch.optim.Optimizer,
    input_ids: Tensor, attention_mask: Tensor | None = None, *,
    label_smoothing: float = 0.0, gradient_clip_norm: float = 1.0,
) -> TextPretrainingLoss:
    """Perform one guarded optimizer update on the native causal text objective."""
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch optimizer")
    if not torch.isfinite(torch.tensor(gradient_clip_norm)) or gradient_clip_norm <= 0:
        raise ValueError("gradient_clip_norm must be finite and positive")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses = causal_text_loss(
        model, input_ids, attention_mask, label_smoothing=label_smoothing,
    )
    if not bool(torch.isfinite(losses.total)):
        raise RuntimeError("native text loss is not finite")
    losses.total.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
    if not bool(torch.isfinite(norm)):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("native text gradients are not finite")
    optimizer.step()
    return losses
