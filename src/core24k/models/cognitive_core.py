"""Native, randomly initialized 24K cognitive transformer.

This is an original trainable architecture scaffold, not a pretrained language model
or a claim of useful intelligence before data-driven training and evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class CognitiveOutput:
    token_logits: Tensor
    value: Tensor
    action_logits: Tensor


class NativeCognitiveCore(nn.Module):
    """Causal sequence model with language, value-estimation, and action heads."""

    architecture_id = "24k-native-cognitive-transformer"
    architecture_revision = "1"

    def __init__(
        self,
        *,
        vocab_size: int,
        width: int = 256,
        depth: int = 6,
        heads: int = 8,
        max_sequence_length: int = 2048,
        num_actions: int = 16,
        pad_token_id: int = 0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if min(vocab_size, width, depth, heads, max_sequence_length, num_actions) <= 0:
            raise ValueError("model dimensions must be positive")
        if width % heads:
            raise ValueError("width must be divisible by heads")
        if not 0 <= pad_token_id < vocab_size:
            raise ValueError("pad_token_id must be inside the vocabulary")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.vocab_size = vocab_size
        self.width = width
        self.max_sequence_length = max_sequence_length
        self.num_actions = num_actions
        self.pad_token_id = pad_token_id

        self.token_embedding = nn.Embedding(vocab_size, width, padding_idx=pad_token_id)
        self.position_embedding = nn.Embedding(max_sequence_length, width)
        self.input_dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=heads,
            dim_feedforward=width * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.layers = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(width)
        self.token_head = nn.Linear(width, vocab_size, bias=False)
        self.token_head.weight = self.token_embedding.weight
        self.value_head = nn.Sequential(
            nn.Linear(width, width // 2 or 1),
            nn.GELU(),
            nn.Linear(width // 2 or 1, 1),
        )
        self.action_head = nn.Linear(width, num_actions)

    def forward(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> CognitiveOutput:
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must have shape [batch, non-empty sequence]")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("input_ids must use an integer token dtype")
        batch_size, sequence_length = input_ids.shape
        if sequence_length > self.max_sequence_length:
            raise ValueError("input sequence exceeds max_sequence_length")
        if attention_mask is None:
            valid = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            if attention_mask.shape != input_ids.shape:
                raise ValueError("attention_mask must match input_ids shape")
            valid = attention_mask.to(device=input_ids.device, dtype=torch.bool)
        if not bool(valid.any(dim=1).all()):
            raise ValueError("each sequence must contain at least one valid token")

        positions = torch.arange(sequence_length, device=input_ids.device)
        hidden = self.token_embedding(input_ids) + self.position_embedding(positions)[None, :, :]
        hidden = self.input_dropout(hidden)
        causal_mask = torch.triu(
            torch.ones(sequence_length, sequence_length, device=input_ids.device, dtype=torch.bool),
            diagonal=1,
        )
        hidden = self.layers(
            hidden,
            mask=causal_mask,
            src_key_padding_mask=~valid,
        )
        hidden = self.final_norm(hidden)
        token_logits = self.token_head(hidden)

        position_ids = torch.arange(sequence_length, device=input_ids.device)[None, :]
        last_valid = position_ids.expand(batch_size, -1).masked_fill(~valid, -1).max(dim=1).values
        pooled = hidden[torch.arange(batch_size, device=input_ids.device), last_valid]
        value = self.value_head(pooled).squeeze(-1)
        action_logits = self.action_head(pooled)
        return CognitiveOutput(token_logits, value, action_logits)
