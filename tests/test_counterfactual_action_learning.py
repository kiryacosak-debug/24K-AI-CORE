import pytest
import torch

from core24k.data.cognitive_experiences import (
    ActionOntology, CognitiveTrainingExample, NativeCognitiveDataset,
)
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.training.cognition import cognitive_training_loss


class TinyTokenizer:
    BOS_ID = 1
    EOS_ID = 2
    PAD_ID = 0

    def encode(self, text, add_bos=True, add_eos=True):
        return [1, 4, 5, 2]


def _example(**kwargs):
    values = dict(
        example_id="e1", group_id="g1", text="observed action",
        action_id="move", value_target=0.2, source="source",
        license_id="license", rights_verified=True,
    )
    values.update(kwargs)
    return CognitiveTrainingExample(**values)


def test_dataset_carries_only_explicitly_observed_intervention_values():
    ontology = ActionOntology("actions-v1", ("move", "wait", "turn"))
    dataset = NativeCognitiveDataset(
        [_example(counterfactual_action_values={"wait": -0.4, "turn": 0.7})],
        TinyTokenizer(), ontology, max_length=16,
    )
    row = dataset[0]
    assert row["counterfactual_action_values"].tolist() == pytest.approx([0.0, -0.4, 0.7])
    assert row["counterfactual_action_value_mask"].tolist() == [False, True, True]


def test_intervention_outcomes_train_only_the_observed_alternative_values():
    torch.manual_seed(2404)
    model = NativeCognitiveCore(
        vocab_size=32, width=16, depth=1, heads=4,
        max_sequence_length=32, num_actions=3,
    )
    batch = {
        "input_ids": torch.tensor([[1, 4, 7, 2]]),
        "counterfactual_action_value_targets": torch.tensor([[0.0, -0.4, 0.7]]),
        "counterfactual_action_value_mask": torch.tensor([[False, True, True]]),
    }
    metrics = cognitive_training_loss(model, batch)
    assert metrics["counterfactual_action_value_loss"].item() > 0
    metrics["loss"].backward()
    grads = [p.grad for p in model.action_outcome_value_head.parameters()]
    assert any(g is not None and torch.count_nonzero(g).item() for g in grads)


def test_counterfactual_targets_require_matching_explicit_mask():
    model = NativeCognitiveCore(
        vocab_size=32, width=16, depth=1, heads=4,
        max_sequence_length=32, num_actions=3,
    )
    with pytest.raises(ValueError, match="supplied together"):
        cognitive_training_loss(model, {
            "input_ids": torch.tensor([[1, 4, 7, 2]]),
            "counterfactual_action_value_targets": torch.zeros(1, 3),
        })
