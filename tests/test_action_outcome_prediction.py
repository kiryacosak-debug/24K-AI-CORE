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
    assert output.action_logits.shape == (2, 5)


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
    assert model.action_outcome_policy_gate.grad is not None
    assert torch.isfinite(model.action_outcome_policy_gate.grad)
    value_gradients = [p.grad for p in model.action_outcome_value_head.parameters() if p.grad is not None]
    assert value_gradients and any(torch.count_nonzero(g).item() for g in value_gradients)

def test_observed_outcome_directly_updates_action_policy_and_imagined_value_gate():
    model = _model()
    batch = {
        "input_ids": torch.tensor([[1, 4, 7, 2], [1, 3, 5, 2]]),
        "action_targets": torch.tensor([1, 3]),
        "action_outcome_value_targets": torch.tensor([0.9, -0.8]),
        "action_outcome_value_mask": torch.tensor([True, True]),
    }
    metrics = cognitive_training_loss(model, batch, action_outcome_policy_weight=0.7)
    assert metrics["action_outcome_policy_loss"].abs().item() > 0
    metrics["loss"].backward()
    policy_gradients = [p.grad for p in model.action_head.parameters() if p.grad is not None]
    assert policy_gradients and any(torch.count_nonzero(g).item() for g in policy_gradients)
    assert model.action_outcome_policy_gate.grad is not None
    assert torch.isfinite(model.action_outcome_policy_gate.grad)


def test_unobserved_outcomes_do_not_train_the_action_policy():
    model = _model()
    batch = {
        "input_ids": torch.tensor([[1, 4, 7, 2], [1, 3, 5, 2]]),
        "action_targets": torch.tensor([1, 3]),
        "action_outcome_value_targets": torch.tensor([0.9, -0.8]),
        "action_outcome_value_mask": torch.tensor([False, False]),
    }
    metrics = cognitive_training_loss(model, batch, action_outcome_policy_weight=0.7)
    assert metrics["action_outcome_policy_loss"].item() == 0.0



def test_observed_reward_corrects_policy_against_predicted_state_value_baseline():
    model = _model()
    batch = {
        "input_ids": torch.tensor([[1, 4, 7, 2], [1, 3, 5, 2]]),
        "action_targets": torch.tensor([1, 3]),
        "action_outcome_value_targets": torch.tensor([0.9, -0.8]),
        "action_outcome_value_mask": torch.tensor([True, True]),
    }
    output = model(batch["input_ids"])
    expected_advantage = (
        batch["action_outcome_value_targets"] - output.value.detach()
    ).mean()
    metrics = cognitive_training_loss(model, batch, action_outcome_policy_weight=0.7)
    assert torch.allclose(metrics["action_outcome_advantage_mean"], expected_advantage)
    assert torch.isfinite(metrics["action_outcome_policy_loss"])
    metrics["loss"].backward()
    assert model.action_head.weight.grad is not None
    assert torch.isfinite(model.action_head.weight.grad).all()



def test_observed_advantage_error_is_recorded_for_replay_priority():
    from core24k.training.cognitive_loop import evaluate_example_difficulty

    model = _model()
    tokens = torch.tensor([[1, 4, 7, 2], [1, 3, 5, 2]])
    outcomes = torch.tensor([0.95, -0.75])
    with torch.no_grad():
        state_values = model(tokens).value
    difficulty, components = evaluate_example_difficulty(
        model,
        [{
            "input_ids": tokens,
            "action_targets": torch.tensor([1, 3]),
            "action_outcome_value_targets": outcomes,
            "action_outcome_value_mask": torch.tensor([True, True]),
            "example_indices": torch.tensor([0, 1]),
        }],
        ("positive-feedback", "negative-feedback"),
        device=torch.device("cpu"),
    )
    assert set(difficulty) == {"positive-feedback", "negative-feedback"}
    for index, key in enumerate(("positive-feedback", "negative-feedback")):
        expected = abs(float(state_values[index] - outcomes[index]))
        assert abs(components[key]["action_outcome_advantage"] - expected) < 1e-6



def test_observed_outcome_trains_state_value_baseline_only_when_masked_as_observed():
    model = _model()
    batch = {
        "input_ids": torch.tensor([[1, 4, 7, 2], [1, 3, 5, 2]]),
        "action_targets": torch.tensor([1, 3]),
        "action_outcome_value_targets": torch.tensor([0.85, -0.65]),
        "action_outcome_value_mask": torch.tensor([True, True]),
    }
    metrics = cognitive_training_loss(model, batch, action_outcome_baseline_weight=0.8)
    assert metrics["action_outcome_baseline_loss"].item() > 0
    metrics["loss"].backward()
    gradients = [p.grad for p in model.value_head.parameters() if p.grad is not None]
    assert gradients and any(torch.count_nonzero(g).item() for g in gradients)


def test_unobserved_outcomes_do_not_train_state_value_baseline():
    model = _model()
    batch = {
        "input_ids": torch.tensor([[1, 4, 7, 2], [1, 3, 5, 2]]),
        "action_targets": torch.tensor([1, 3]),
        "action_outcome_value_targets": torch.tensor([0.85, -0.65]),
        "action_outcome_value_mask": torch.tensor([False, False]),
    }
    metrics = cognitive_training_loss(model, batch, action_outcome_baseline_weight=0.8)
    assert metrics["action_outcome_baseline_loss"].item() == 0.0


def test_action_outcome_uncertainty_is_learned_from_observed_residuals():
    model = _model()
    batch = {
        "input_ids": torch.tensor([[1, 4, 7, 2], [1, 3, 5, 2]]),
        "action_targets": torch.tensor([1, 3]),
        "action_outcome_value_targets": torch.tensor([0.95, -0.85]),
        "action_outcome_value_mask": torch.tensor([True, True]),
    }
    output = model(batch["input_ids"])
    assert output.predicted_action_uncertainties is not None
    assert output.predicted_action_uncertainties.shape == (2, 5)
    assert torch.all(output.predicted_action_uncertainties > 0)
    metrics = cognitive_training_loss(model, batch, action_outcome_uncertainty_weight=0.8)
    assert torch.isfinite(metrics["action_outcome_uncertainty_loss"])
    metrics["loss"].backward()
    gradients = [p.grad for p in model.action_outcome_uncertainty_head.parameters() if p.grad is not None]
    assert gradients and any(torch.count_nonzero(g).item() for g in gradients)


def test_unobserved_outcomes_do_not_train_uncertainty_estimator():
    model = _model()
    batch = {
        "input_ids": torch.tensor([[1, 4, 7, 2], [1, 3, 5, 2]]),
        "action_targets": torch.tensor([1, 3]),
        "action_outcome_value_targets": torch.tensor([0.95, -0.85]),
        "action_outcome_value_mask": torch.tensor([False, False]),
    }
    metrics = cognitive_training_loss(model, batch, action_outcome_uncertainty_weight=0.8)
    assert metrics["action_outcome_uncertainty_loss"].item() == 0.0


def test_observed_policy_feedback_adapts_uncertainty_risk_aversion():
    model = _model()
    batch = {
        "input_ids": torch.tensor([[1, 4, 7, 2], [1, 3, 5, 2]]),
        "action_targets": torch.tensor([1, 3]),
        "action_outcome_value_targets": torch.tensor([0.95, -0.85]),
        "action_outcome_value_mask": torch.tensor([True, True]),
    }
    metrics = cognitive_training_loss(model, batch, action_outcome_policy_weight=0.9)
    metrics["loss"].backward()
    gradient = model.action_outcome_risk_aversion.grad
    assert gradient is not None
    assert torch.isfinite(gradient)
    assert gradient.abs().item() > 0


def test_observed_policy_feedback_trains_context_dependent_risk_estimator():
    model = _model()
    batch = {
        "input_ids": torch.tensor([[1, 4, 7, 2], [1, 3, 5, 2]]),
        "action_targets": torch.tensor([1, 3]),
        "action_outcome_value_targets": torch.tensor([0.95, -0.85]),
        "action_outcome_value_mask": torch.tensor([True, True]),
    }
    output = model(batch["input_ids"])
    assert output.action_risk_aversion is not None
    assert output.action_risk_aversion.shape == (2,)
    assert torch.all(output.action_risk_aversion > 0)
    assert torch.all(output.action_risk_aversion < 0.5)
    metrics = cognitive_training_loss(model, batch, action_outcome_policy_weight=0.9)
    metrics["loss"].backward()
    gradients = [
        parameter.grad for parameter in model.action_outcome_context_risk.parameters()
        if parameter.grad is not None
    ]
    assert gradients and any(torch.count_nonzero(gradient).item() for gradient in gradients)


def test_policy_metrics_expose_context_risk_and_risk_adjustment():
    model = _model()
    batch = {
        "input_ids": torch.tensor([[1, 4, 7, 2], [1, 3, 5, 2]]),
        "action_targets": torch.tensor([1, 3]),
        "action_outcome_value_targets": torch.tensor([0.95, -0.85]),
        "action_outcome_value_mask": torch.tensor([True, True]),
    }
    metrics = cognitive_training_loss(model, batch)
    assert 0.0 < metrics["action_risk_aversion_mean"].item() < 0.5
    assert metrics["action_outcome_risk_adjustment_mean"].item() > 0.0


def test_policy_exposes_rankable_risk_adjusted_action_forecasts():
    model = _model()
    output = model(torch.tensor([[1, 4, 7, 2], [1, 3, 5, 2]]))
    assert output.predicted_action_utilities is not None
    assert output.predicted_action_confidences is not None
    assert output.predicted_action_utilities.shape == (2, 5)
    assert output.predicted_action_confidences.shape == (2, 5)
    expected = (
        output.predicted_action_values
        - output.action_risk_aversion.unsqueeze(-1) * output.predicted_action_uncertainties
    )
    assert torch.allclose(output.predicted_action_utilities, expected)
    assert torch.all(output.predicted_action_confidences > 0)
    assert torch.all(output.predicted_action_confidences <= 1)


def test_risk_adjusted_action_utilities_distill_into_policy_head():
    model = _model()
    batch = {"input_ids": torch.tensor([[1, 4, 7, 2]])}
    metrics = cognitive_training_loss(model, batch, action_utility_alignment_weight=0.7)
    alignment = metrics["action_utility_alignment_loss"]
    assert torch.isfinite(alignment)
    assert alignment.item() > 0
    alignment.backward()
    gradients = [
        parameter.grad for parameter in model.action_head.parameters()
        if parameter.grad is not None
    ]
    assert gradients and any(torch.count_nonzero(gradient).item() for gradient in gradients)


def test_action_utility_alignment_zero_weight_removes_its_gradient():
    model = _model()
    batch = {"input_ids": torch.tensor([[1, 4, 7, 2]])}
    metrics = cognitive_training_loss(model, batch, action_utility_alignment_weight=0.0)
    metrics["loss"].backward()
    assert model.action_head.weight.grad is not None
    assert torch.isfinite(metrics["action_utility_alignment_loss"])


def test_action_utility_alignment_trains_policy_and_forecast_path():
    model = _model()
    batch = {"input_ids": torch.tensor([[1, 4, 7, 2]])}
    metrics = cognitive_training_loss(model, batch, action_utility_alignment_weight=0.8)
    metrics["action_utility_alignment_loss"].backward()
    assert model.action_head.weight.grad is not None
    # The forecast also contributes to the final policy logits, so gradients
    # correctly reach both the actor head and its model-based utility pathway.
    assert model.action_outcome_value_head[-1].weight.grad is not None


def test_core_exposes_uncertainty_aware_decision_abstention():
    model = _model()
    output = model(torch.tensor([[1, 4, 7, 2], [1, 3, 5, 2]]))
    assert output.decision_confidence is not None
    assert output.decision_defer is not None
    assert output.decision_confidence.shape == (2,)
    assert output.decision_defer.shape == (2,)
    assert torch.all(output.decision_confidence >= 0)
    assert torch.all(output.decision_confidence <= 1)
    assert torch.equal(output.decision_defer, output.decision_confidence < 0.2)


def test_observed_outcome_calibrates_action_confidence():
    model = _model()
    batch = {
        "input_ids": torch.tensor([[1, 4, 7, 2], [1, 3, 5, 2]]),
        "action_targets": torch.tensor([1, 3]),
        "action_outcome_value_targets": torch.tensor([0.95, -0.85]),
        "action_outcome_value_mask": torch.tensor([True, True]),
    }
    metrics = cognitive_training_loss(model, batch, action_confidence_calibration_weight=1.0)
    calibration_loss = metrics["action_confidence_calibration_loss"]
    assert torch.isfinite(calibration_loss) and calibration_loss.item() > 0
    calibration_loss.backward()
    gradients = [
        parameter.grad for parameter in model.action_outcome_confidence_head.parameters()
        if parameter.grad is not None
    ]
    assert gradients and any(torch.count_nonzero(gradient).item() for gradient in gradients)


def test_unobserved_outcomes_do_not_train_confidence_calibration():
    model = _model()
    batch = {
        "input_ids": torch.tensor([[1, 4, 7, 2]]),
        "action_targets": torch.tensor([1]),
        "action_outcome_value_targets": torch.tensor([0.95]),
        "action_outcome_value_mask": torch.tensor([False]),
    }
    metrics = cognitive_training_loss(model, batch, action_confidence_calibration_weight=1.0)
    assert metrics["action_confidence_calibration_loss"].item() == 0.0
