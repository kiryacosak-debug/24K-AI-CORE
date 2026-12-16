import pytest
import torch

from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.training.cognitive_loop import (
    CognitiveTrainingConfig, evaluate_cognitive, train_cognitive_epoch,
)


def make_model():
    torch.manual_seed(41)
    return NativeCognitiveCore(
        vocab_size=280, width=32, depth=1, heads=4,
        max_sequence_length=16, num_actions=4, pad_token_id=256,
        semantic_relation_types=8,
    )


def graph_batches():
    return [{
        "input_ids": torch.tensor([[257, 10, 11, 258]]),
        "semantic_node_features": torch.randn(1, 3, 32),
        "semantic_edge_index": torch.tensor([[[0, 1], [1, 2]]]),
        "semantic_relation_ids": torch.tensor([[2, 5]]),
        "semantic_transition_mask": torch.tensor([[True, True]]),
    }]


def test_epoch_training_and_evaluation_include_semantic_event_learning():
    config = CognitiveTrainingConfig(semantic_event_transition_weight=1.0)
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    trained = train_cognitive_epoch(
        model, graph_batches(), optimizer, device=torch.device("cpu"), config=config,
    )
    assert trained["semantic_event_transition_loss"] > 0
    evaluated = evaluate_cognitive(
        model, graph_batches(), device=torch.device("cpu"), config=config,
    )
    assert evaluated["semantic_event_transition_loss"] > 0
    assert evaluated["loss"] > 0


def test_training_config_rejects_negative_semantic_weights():
    with pytest.raises(ValueError, match="non-negative"):
        CognitiveTrainingConfig(semantic_event_transition_weight=-0.1).validate()
