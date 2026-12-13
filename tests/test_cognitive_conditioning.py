import pytest
import torch

from core24k.conditioning.cognitive import CognitiveCoreTextConditioner
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.tokenization import NativeBPETokenizer


def _conditioner(width: int = 16) -> CognitiveCoreTextConditioner:
    model = NativeCognitiveCore(
        vocab_size=259, width=width, depth=1, heads=4,
        max_sequence_length=32, num_actions=2, dropout=0.0,
    )
    return CognitiveCoreTextConditioner(
        model=model, tokenizer=NativeBPETokenizer(), context_dim=width,
    )


def test_conditioner_returns_cognitive_workspace_context() -> None:
    conditioner = _conditioner()
    context, mask = conditioner.encode("a native 24K prompt", device=torch.device("cpu"))
    assert context.shape == (1, 1, 16)
    assert mask.shape == (1, 1)
    assert mask.dtype == torch.bool
    assert bool(torch.isfinite(context).all())


def test_conditioner_preserves_training_mode() -> None:
    conditioner = _conditioner()
    conditioner.model.train()
    conditioner.encode("preserve model mode", device=torch.device("cpu"))
    assert conditioner.model.training


def test_conditioner_rejects_unmatched_generator_width() -> None:
    model = NativeCognitiveCore(
        vocab_size=259, width=16, depth=1, heads=4,
        max_sequence_length=32, num_actions=2,
    )
    with pytest.raises(ValueError, match="cognitive width"):
        CognitiveCoreTextConditioner(
            model=model, tokenizer=NativeBPETokenizer(), context_dim=32,
        )
