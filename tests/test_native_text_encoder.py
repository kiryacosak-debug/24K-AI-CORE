import torch
import pytest

from core24k.models.text_encoder import NativeTextEncoder
from core24k.training.text_pretraining import causal_text_loss, train_text_step


def make_model():
    return NativeTextEncoder(
        vocab_size=300, width=32, depth=2, heads=4, context_dim=48,
        max_sequence_length=16, pad_token_id=256,
    )


def test_native_text_encoder_produces_flowdit_context_and_causal_logits():
    model = make_model()
    ids = torch.tensor([[257, 12, 13, 258, 256], [257, 20, 21, 22, 258]])
    mask = ids.ne(256)
    output = model(ids, mask)
    assert output.hidden_states.shape == (2, 5, 32)
    assert output.context_states.shape == (2, 5, 48)
    assert output.logits.shape == (2, 5, 300)
    assert torch.isfinite(output.pooled).all()


def test_causal_text_objective_updates_native_encoder_and_language_head():
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ids = torch.tensor([[257, 12, 13, 14, 258], [257, 20, 21, 22, 258]])
    before = model.token_embedding.weight.detach().clone()
    result = train_text_step(model, optimizer, ids, ids.ne(256))
    assert result.supervised_tokens == 8
    assert torch.isfinite(result.total)
    assert not torch.equal(before, model.token_embedding.weight)


def test_causal_text_loss_ignores_padding_targets():
    model = make_model()
    ids = torch.tensor([[257, 12, 258, 256, 256]])
    mask = ids.ne(256)
    result = causal_text_loss(model, ids, mask)
    assert result.supervised_tokens == 2


def test_native_text_encoder_rejects_all_padding_sequence():
    model = make_model()
    with pytest.raises(ValueError, match="visible token"):
        model(torch.full((1, 4), 256, dtype=torch.long))


def test_native_text_encoder_rejects_sequence_beyond_context_window():
    model = make_model()
    with pytest.raises(ValueError, match="configured bounds"):
        model(torch.ones((1, 17), dtype=torch.long))
