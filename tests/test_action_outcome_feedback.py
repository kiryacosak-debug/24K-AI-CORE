import torch

from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.training.cognition import cognitive_training_loss


def _model():
    torch.manual_seed(73)
    return NativeCognitiveCore(
        vocab_size=32, width=16, depth=1, heads=4,
        max_sequence_length=32, num_actions=5,
    )


def test_observed_action_feedback_corrects_predicted_outcome_value():
    model = _model()
    batch = {
        "input_ids": torch.tensor([[1, 4, 7, 2], [1, 3, 5, 2]]),
        "action_targets": torch.tensor([1, 3]),
        "action_outcome_value_targets": torch.tensor([0.8, -0.4]),
    }
    metrics = cognitive_training_loss(model, batch, action_outcome_value_weight=0.7)
    assert metrics["action_outcome_value_loss"].item() > 0
    metrics["loss"].backward()
    gate_grad = model.action_outcome_policy_gate.grad
    assert gate_grad is not None and torch.isfinite(gate_grad)
    value_grads = [p.grad for p in model.action_outcome_value_head.parameters() if p.grad is not None]
    assert value_grads and any(torch.count_nonzero(g).item() for g in value_grads)
    predictor_grads = [p.grad for p in model.action_outcome_predictor.parameters() if p.grad is not None]
    assert predictor_grads and any(torch.count_nonzero(g).item() for g in predictor_grads)


def test_outcome_value_feedback_requires_an_observed_action():
    model = _model()
    batch = {
        "input_ids": torch.tensor([[1, 4, 7, 2]]),
        "action_outcome_value_targets": torch.tensor([1.0]),
    }
    try:
        cognitive_training_loss(model, batch)
    except ValueError as exc:
        assert "require action_targets" in str(exc)
    else:
        raise AssertionError("feedback without an observed action must be rejected")
