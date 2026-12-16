"""Native trainable text encoder for 24K multimodal generation.

The encoder is initialized from scratch, consumes NativeBPETokenizer IDs, learns
causal language structure, and exposes token states in the context space expected
by FlowDiT. It is an architecture, not a pretrained language model.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class NativeTextOutput:
    hidden_states: Tensor
    context_states: Tensor
    attention_mask: Tensor
    pooled: Tensor
    logits: Tensor


class NativeTextEncoder(nn.Module):
    """Causal transformer text backbone with a FlowDiT-compatible context projection."""

    architecture_id = "24k-native-text-encoder"
    architecture_revision = "1"

    def __init__(
        self, *, vocab_size: int, width: int = 512, depth: int = 8,
        heads: int = 8, context_dim: int = 768, max_sequence_length: int = 512,
        dropout: float = 0.0, pad_token_id: int = 256,
    ) -> None:
        super().__init__()
        if min(vocab_size, width, depth, heads, context_dim, max_sequence_length) <= 0:
            raise ValueError("text encoder dimensions must be positive")
        if width % heads:
            raise ValueError("width must be divisible by heads")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0,1)")
        if not 0 <= pad_token_id < vocab_size:
            raise ValueError("pad_token_id must be inside vocabulary")
        self.vocab_size = vocab_size
        self.width = width
        self.context_dim = context_dim
        self.max_sequence_length = max_sequence_length
        self.pad_token_id = pad_token_id
        self.token_embedding = nn.Embedding(vocab_size, width, padding_idx=pad_token_id)
        self.position_embedding = nn.Embedding(max_sequence_length, width)
        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=width * 4,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=depth, enable_nested_tensor=False,
        )
        self.final_norm = nn.LayerNorm(width)
        self.context_projection = nn.Sequential(
            nn.Linear(width, context_dim), nn.LayerNorm(context_dim),
        )
        self.language_head = nn.Linear(width, vocab_size, bias=False)
        self.language_head.weight = self.token_embedding.weight

    def forward(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> NativeTextOutput:
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be int64 with shape [batch, sequence]")
        batch, length = input_ids.shape
        if batch < 1 or length < 1 or length > self.max_sequence_length:
            raise ValueError("input sequence length must be within configured bounds")
        if bool(torch.any((input_ids < 0) | (input_ids >= self.vocab_size))):
            raise ValueError("input_ids contain tokens outside the vocabulary")
        if attention_mask is None:
            attention_mask = input_ids.ne(self.pad_token_id)
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must match input_ids")
        attention_mask = attention_mask.to(device=input_ids.device, dtype=torch.bool)
        if bool(torch.any(~attention_mask.any(dim=1))):
            raise ValueError("each sequence must contain at least one visible token")
        positions = torch.arange(length, device=input_ids.device).unsqueeze(0)
        hidden = self.token_embedding(input_ids) + self.position_embedding(positions)
        causal_mask = torch.triu(
            torch.ones(length, length, device=input_ids.device, dtype=torch.bool), diagonal=1,
        )
        hidden = self.transformer(
            hidden, mask=causal_mask, src_key_padding_mask=~attention_mask,
        )
        hidden = self.final_norm(hidden)
        context = self.context_projection(hidden)
        weights = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)
        logits = self.language_head(hidden)
        return NativeTextOutput(hidden, context, attention_mask, pooled, logits)
