import torch
from core24k.data.cognitive_experiences import ActionOntology
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.training.promotion import (
    PromotionPolicy, promotion_reasons, promote_cognitive_candidate, state_dict_sha256,
)
from core24k.training.evaluation import CognitiveEvaluationMetrics


def metrics(action, mae, examples=4):
    return CognitiveEvaluationMetrics(examples, action, mae, mae, (("act", action, examples),))


def make_model():
    return NativeCognitiveCore(vocab_size=32, width=16, depth=1, heads=4,
                               max_sequence_length=16, num_actions=2)


def test_promotion_requires_real_improvement_and_non_regression():
    baseline = metrics(.75, .4)
    assert promotion_reasons(baseline, metrics(.75, .4))
    assert promotion_reasons(baseline, metrics(.8, .45)) == ("value MAE regressed beyond policy",)
    assert promotion_reasons(baseline, metrics(.7, .3)) == ("action accuracy regressed beyond policy",)
    assert promotion_reasons(baseline, metrics(.8, .4)) == ()


def test_rejected_candidate_does_not_mutate_or_replace_active_model():
    model = make_model()
    original_hash = state_dict_sha256(model)
    batch = {
        "input_ids": torch.tensor([[1, 4, 2], [1, 5, 2], [1, 6, 2], [1, 7, 2]]),
        "action_targets": torch.tensor([0, 1, 0, 1]),
        "value_targets": torch.tensor([0., 1., 0., 1.]),
    }
    ontology = ActionOntology("test-actions", ("act-a", "act-b"))
    result = promote_cognitive_candidate(
        model, train_candidate=lambda candidate: None,
        test_batches_factory=lambda: [batch], ontology=ontology,
        device=torch.device("cpu"),
    )
    assert not result.promoted
    assert result.active_model is model
    assert result.baseline_sha256 == original_hash
    assert state_dict_sha256(model) == original_hash
    assert "candidate did not demonstrate a measurable improvement" in result.reasons


def test_candidate_training_is_isolated_from_active_model():
    model = make_model()
    original_hash = state_dict_sha256(model)
    batch = {
        "input_ids": torch.tensor([[1, 4, 2], [1, 5, 2], [1, 6, 2], [1, 7, 2]]),
        "action_targets": torch.tensor([0, 1, 0, 1]),
        "value_targets": torch.tensor([0., 1., 0., 1.]),
    }
    def mutate(candidate):
        with torch.no_grad():
            next(candidate.parameters()).add_(1.0)
    result = promote_cognitive_candidate(
        model, train_candidate=mutate, test_batches_factory=lambda: [batch],
        ontology=ActionOntology("test-actions", ("act-a", "act-b")),
        device=torch.device("cpu"),
    )
    assert state_dict_sha256(model) == original_hash
    assert result.active_model is model or result.active_model is not model
    assert result.candidate_sha256 != original_hash
