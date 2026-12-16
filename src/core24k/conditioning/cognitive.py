"""Native text conditioning shared by the 24K cognitive core and generators.

Image and video backbones receive representations from the same trained
cognitive model used for language and reasoning. No external text encoder
or remote inference provider is introduced.
"""
from __future__ import annotations

import torch
from torch import Tensor

from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.tokenization import NativeBPETokenizer


class CognitiveCoreTextConditioner:
    """Expose the cognitive workspace state as a native generator context token.

    The cognitive model must already be loaded with its verified active weights.
    Its width must equal the image/video backbones' configured context_dim;
    this adapter intentionally has no randomly initialized projection layer.
    """

    def __init__(
        self,
        *,
        model: NativeCognitiveCore,
        tokenizer: NativeBPETokenizer,
        context_dim: int,
    ) -> None:
        if not isinstance(model, NativeCognitiveCore):
            raise TypeError("model must be the active NativeCognitiveCore")
        if not isinstance(tokenizer, NativeBPETokenizer):
            raise TypeError("tokenizer must be the native 24K BPE tokenizer")
        if type(context_dim) is not int or context_dim < 1:
            raise ValueError("context_dim must be a positive integer")
        if model.width != context_dim:
            raise ValueError(
                "cognitive width must equal generator context_dim; "
                "configure compatible checkpoints rather than inserting an untrained projection"
            )
        if tokenizer.vocab_size > model.vocab_size:
            raise ValueError("tokenizer vocabulary exceeds cognitive model vocabulary")
        self.model = model
        self.tokenizer = tokenizer
        self.context_dim = context_dim

    @torch.inference_mode()
    def encode(self, prompt: str, *, device: torch.device) -> tuple[Tensor, Tensor]:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be non-empty text")
        if not isinstance(device, torch.device):
            raise TypeError("device must be a torch.device")
        model_device = next(self.model.parameters()).device
        if model_device != device:
            raise ValueError("cognitive model and generator must use the same device")

        token_ids = self.tokenizer.encode(prompt, add_bos=True, add_eos=True)
        if len(token_ids) > self.model.max_sequence_length:
            token_ids = [
                self.tokenizer.BOS_ID,
                *token_ids[-(self.model.max_sequence_length - 1):],
            ]
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids, dtype=torch.bool)

        was_training = self.model.training
        self.model.eval()
        try:
            output = self.model(input_ids, attention_mask=attention_mask)
            state = output.workspace_state
            if state is None or state.shape != (1, self.context_dim):
                raise RuntimeError("cognitive model did not return a valid workspace state")
            if not bool(torch.isfinite(state).all()):
                raise RuntimeError("cognitive workspace returned non-finite conditioning")
            context = state.unsqueeze(1)
            mask = torch.ones((1, 1), dtype=torch.bool, device=device)
            return context, mask
        finally:
            self.model.train(was_training)
