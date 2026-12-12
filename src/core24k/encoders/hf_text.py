"""Adapter for an already-loaded Hugging Face tokenizer and text model."""
from __future__ import annotations

from typing import Any, Sequence

from .contracts import TextEncoding


class HuggingFaceTextEncoderAdapter:
    def __init__(
        self,
        tokenizer: Any,
        model: Any,
        *,
        encoder_id: str,
        revision: str,
        tokenizer_id: str | None = None,
        tokenizer_revision: str | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.model = model
        self.encoder_id = encoder_id
        self.revision = revision
        self.tokenizer_id = tokenizer_id or getattr(tokenizer, "name_or_path", None) or encoder_id
        self.tokenizer_revision = tokenizer_revision or revision
        config = model.config
        dimension = getattr(config, "hidden_size", None)
        if dimension is None:
            dimension = getattr(config, "d_model", None)
        if dimension is None or int(dimension) <= 0:
            raise ValueError("text model config must expose hidden_size or d_model")
        self.context_dim = int(dimension)

    def encode(self, prompts: Sequence[str], *, max_length: int | None = None) -> TextEncoding:
        if not prompts or any(not isinstance(item, str) or not item.strip() for item in prompts):
            raise ValueError("prompts must contain non-empty strings")
        options: dict[str, Any] = {
            "padding": "max_length" if max_length else True,
            "truncation": True,
            "return_tensors": "pt",
        }
        if max_length is not None:
            if max_length <= 0:
                raise ValueError("max_length must be positive")
            options["max_length"] = max_length
        tokens = self.tokenizer(list(prompts), **options)
        try:
            device = next(self.model.parameters()).device
            tokens = {key: value.to(device) for key, value in tokens.items()}
        except (StopIteration, AttributeError):
            pass
        output = self.model(**tokens, return_dict=True)
        hidden = getattr(output, "last_hidden_state", None)
        if hidden is None:
            raise ValueError("text model output must expose last_hidden_state")
        mask = tokens.get("attention_mask")
        if mask is None:
            raise ValueError("tokenizer must return attention_mask")
        if hidden.ndim != 3 or hidden.shape[-1] != self.context_dim:
            raise ValueError("text hidden states do not match declared [batch, tokens, context_dim]")
        if mask.shape[:2] != hidden.shape[:2]:
            raise ValueError("attention mask shape does not match text hidden states")
        return TextEncoding(
            hidden, mask, self.encoder_id, self.revision, self.context_dim,
            self.tokenizer_id, self.tokenizer_revision,
        )
