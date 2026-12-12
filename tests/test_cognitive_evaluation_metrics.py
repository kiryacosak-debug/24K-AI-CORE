import pytest

torch = pytest.importorskip("torch")

from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.evaluation.cognition import (
    aggregate_cognitive_metrics,
    evaluate_cognitive_batch,
)


def make_model():
    torch.manual_seed(24)
    return NativeCognitiveCore(
        vocab_size=280, width=32, depth=1, heads=4,
        max_sequence_length=16, num_actions=4, pad_token_id=256,
    )


def test_language_metrics_ignore_padding_and_are_finite():
    model = make_model()
    batch = {
        "input_ids": torch.tensor([[257, 10, 11, 258], [257, 12, 258, 256]]),
        "attention_mask": torch.tensor(
            [[1, 1, 1, 1], [1, 1, 1, 0]], dtype=torch.bool
        ),
    }
    metrics = evaluate_cognitive_batch(model, batch)
    assert metrics["token_count"] == 5
    assert 0.0 <= metrics["token_accuracy"] <= 1.0
    assert metrics["token_loss"] > 0
    assert metrics["perplexity"] >= 1.0


def test_optional_value_and_action_metrics_are_reported():
    model = make_model()
    batch = {
        "input_ids": torch.tensor([[257, 10, 11, 258], [257, 12, 258, 256]]),
        "attention_mask": torch.tensor(
            [[1, 1, 1, 1], [1, 1, 1, 0]], dtype=torch.bool
        ),
        "value_targets": torch.tensor([0.5, -0.5]),
        "action_targets": torch.tensor([1, 2]),
    }
    metrics = evaluate_cognitive_batch(model, batch)
    assert metrics["value_mae"] >= 0
    assert 0.0 <= metrics["action_accuracy"] <= 1.0


def test_aggregate_weights_language_metrics_by_token_count():
    result = aggregate_cognitive_metrics([
        {"token_count": 2.0, "token_loss": 1.0, "token_accuracy": 0.5},
        {"token_count": 6.0, "token_loss": 3.0, "token_accuracy": 1.0},
    ])
    assert result["token_count"] == 8
    assert result["token_loss"] == pytest.approx(2.5)
    assert result["token_accuracy"] == pytest.approx(0.875)
    assert result["perplexity"] == pytest.approx(torch.exp(torch.tensor(2.5)).item())


def test_aggregate_rejects_empty_metrics():
    with pytest.raises(ValueError):
        aggregate_cognitive_metrics([])
