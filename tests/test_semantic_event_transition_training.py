import torch

from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.training.cognition import cognitive_training_loss, train_cognitive_step


def make_model():
    torch.manual_seed(29)
    return NativeCognitiveCore(
        vocab_size=37, width=32, depth=2, heads=4,
        max_sequence_length=16, num_actions=4, dropout=0.0,
        semantic_relation_types=8,
    )


def make_batch():
    torch.manual_seed(31)
    return {
        "input_ids": torch.tensor([[1, 4, 8, 2]]),
        "semantic_node_features": torch.randn(1, 3, 32),
        "semantic_edge_index": torch.tensor([[[0, 1], [1, 2]]]),
        "semantic_relation_ids": torch.tensor([[2, 5]]),
        "semantic_transition_mask": torch.tensor([[True, True]]),
    }


def test_semantic_event_transition_objective_contributes_to_total_loss():
    model = make_model().eval()
    batch = make_batch()
    without_transition = cognitive_training_loss(
        model, batch, semantic_event_transition_weight=0.0,
    )
    with_transition = cognitive_training_loss(
        model, batch, semantic_event_transition_weight=1.0,
    )
    assert with_transition["semantic_event_transition_loss"] > 0
    assert torch.allclose(
        with_transition["loss"] - without_transition["loss"],
        with_transition["semantic_event_transition_loss"],
        atol=1e-6,
    )


def test_train_step_propagates_semantic_transition_gradients():
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = model.semantic_graph_encoder.event_transition_predictor[-1].weight.detach().clone()
    metrics = train_cognitive_step(
        model, make_batch(), optimizer, semantic_event_transition_weight=1.0,
    )
    assert metrics["semantic_event_transition_loss"] > 0
    assert not torch.equal(
        before, model.semantic_graph_encoder.event_transition_predictor[-1].weight.detach(),
    )
