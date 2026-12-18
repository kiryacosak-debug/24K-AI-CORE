"""Native CTC speech decoding and supervised objective for 24K audio.

The head is trained against the same reversible byte-BPE vocabulary as CORE.
Greedy decoding is deterministic; quality depends entirely on trained weights.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import Tensor
import torch.nn.functional as F


def ctc_speech_loss(
    logits: Tensor,
    targets: Tensor,
    input_lengths: Tensor,
    target_lengths: Tensor,
    *,
    blank_id: int,
) -> Tensor:
    """Compute CTC loss for logits [batch, frames, classes] and flat BPE targets."""
    if not isinstance(logits, Tensor) or logits.ndim != 3:
        raise ValueError("logits must have shape [batch, frames, classes]")
    batch, frames, classes = logits.shape
    if batch < 1 or frames < 1 or classes < 2:
        raise ValueError("CTC logits dimensions must be non-empty")
    if type(blank_id) is not int or not 0 <= blank_id < classes:
        raise ValueError("blank_id must identify a class in the logits vocabulary")
    if targets.ndim != 1 or targets.dtype not in (torch.int32, torch.int64):
        raise ValueError("targets must be a flat integer tensor")
    if input_lengths.shape != (batch,) or target_lengths.shape != (batch,):
        raise ValueError("input_lengths and target_lengths must have one value per batch item")
    if input_lengths.dtype not in (torch.int32, torch.int64) or target_lengths.dtype not in (torch.int32, torch.int64):
        raise ValueError("CTC lengths must use integer tensors")
    if bool((input_lengths < 1).any()) or bool((input_lengths > frames).any()):
        raise ValueError("CTC input lengths must be within available frames")
    if bool((target_lengths < 0).any()):
        raise ValueError("CTC target lengths cannot be negative")
    if int(target_lengths.sum().item()) != int(targets.numel()):
        raise ValueError("flat target count must equal the sum of target_lengths")
    if targets.numel() and (bool((targets < 0).any()) or bool((targets >= classes).any()) or bool((targets == blank_id).any())):
        raise ValueError("CTC targets must be valid non-blank vocabulary IDs")
    return F.ctc_loss(
        logits.log_softmax(dim=-1).transpose(0, 1),
        targets.to(device=logits.device, dtype=torch.long),
        input_lengths.to(device=logits.device, dtype=torch.long),
        target_lengths.to(device=logits.device, dtype=torch.long),
        blank=blank_id, reduction="mean", zero_infinity=False,
    )


@torch.inference_mode()
def ctc_greedy_decode(
    logits: Tensor,
    tokenizer: Any,
    *,
    blank_id: int,
) -> list[str]:
    """Collapse CTC repeats/blanks and decode byte-BPE IDs into UTF-8 text."""
    if not isinstance(logits, Tensor) or logits.ndim != 3:
        raise ValueError("logits must have shape [batch, frames, classes]")
    if not callable(getattr(tokenizer, "decode", None)):
        raise TypeError("tokenizer must provide decode(token_ids)")
    if type(blank_id) is not int or not 0 <= blank_id < logits.shape[-1]:
        raise ValueError("blank_id must identify a class in the logits vocabulary")
    paths = logits.argmax(dim=-1).detach().cpu().tolist()
    decoded: list[str] = []
    for path in paths:
        collapsed: list[int] = []
        previous: int | None = None
        for token_id in path:
            token = int(token_id)
            if token != previous and token != blank_id:
                collapsed.append(token)
            previous = token
        decoded.append(tokenizer.decode(collapsed, errors="replace"))
    return decoded
