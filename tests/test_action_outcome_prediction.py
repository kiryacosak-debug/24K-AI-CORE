import torch

from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.training.cognition import cognitive_training_loss


def _model():
    torch.manual_seed(73)
    return NativeCognitiveCore(
        vocab_size=32, width=16, depth=1, heads=4,
        max_sequence_length=32, num_actions=5,
    )


def test_core_predicts_a_distinct_latent_outcome_for_each_candidate_action():
    model = _model().eval()
    tokens = torch.tensor([[1, 4, 7, 2], [1, 3, 5, 2]])
    with torch.no_grad():
        output = model(tokens)
    assert output.predicted_action_outcomes is not None
    assert output.predicted_action_outcomes.shape == (2, 5, 16)
    assert not torch.allclose(output.predicted_action_outcomes[:, 0], output.predicted_action_outcomes[:, 1])
    assert output.predicted_action_values is not None
    assert output.predicted_action_values.shape == (2, 5)
    expected = model.action_head(model.final_norm(model.layers(
        model.input_dropout(model.token_embedding(tokens) + model.position_embedding(torch.arange(tokens.shape[1]))[None]),
        mask=torch.triu(torch.ones(tokens.shape[1], tokens.shape[1], dtype=torch.bool), diagonal=1),
    )).mean(dim=1)) + torch.sigmoid(model.action_outcome_policy_gate) * output.predicted_action_values
    assert output.action_logits.shape == expected.shape


def test_action_outcome_objective_trains_the_selected_candidate():
    model = _model()
    batch = {
        "input_ids": torch.tensor([[1, 4, 7, 2], [1, 3, 5, 2]]),
        "action_targets": torch.tensor([1, 3]),
        "action_outcome_targets": torch.randn(2, 16),
    }
    metrics = cognitive_training_loss(model, batch, action_outcome_prediction_weight=0.5)
    assert metrics["action_outcome_prediction_loss"].item() > 0
    metrics["loss"].backward()
    gradients = [p.grad for p in model.action_outcome_predictor.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert any(torch.count_nonzero(g).item() for g in gradients)
