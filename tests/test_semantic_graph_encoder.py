import pytest

torch = pytest.importorskip("torch")

from core24k.models.semantic_graph import NativeSemanticGraphEncoder


def test_relation_aware_message_passing_updates_target_nodes():
    torch.manual_seed(4)
    encoder = NativeSemanticGraphEncoder(width=16, num_relations=8, depth=2)
    nodes = torch.randn(1, 3, 16)
    edges = torch.tensor([[[0, 1], [1, 2]]])
    relations = torch.tensor([[1, 3]])
    output = encoder(nodes, edges, relations)
    assert output.node_embeddings.shape == nodes.shape
    assert not torch.allclose(output.node_embeddings[:, 1:], nodes[:, 1:])


def test_graph_encoder_masks_padded_nodes_and_edges():
    encoder = NativeSemanticGraphEncoder(width=8, num_relations=4, depth=1)
    nodes = torch.randn(1, 3, 8)
    edges = torch.tensor([[[0, 1], [1, 2]]])
    relations = torch.tensor([[0, 1]])
    output = encoder(
        nodes, edges, relations,
        node_mask=torch.tensor([[1, 1, 0]], dtype=torch.bool),
        edge_mask=torch.tensor([[1, 0]], dtype=torch.bool),
    )
    assert torch.count_nonzero(output.node_embeddings[:, 2]) == 0


def test_graph_encoder_rejects_unknown_relation_type():
    encoder = NativeSemanticGraphEncoder(width=8, num_relations=4, depth=1)
    with pytest.raises(ValueError, match="unknown relation"):
        encoder(
            torch.randn(1, 2, 8), torch.tensor([[[0, 1]]]),
            torch.tensor([[5]]),
        )


def test_semantic_relation_prediction_loss_trains_relation_head_and_nodes():
    from core24k.training.cognition import semantic_relation_prediction_loss

    encoder = NativeSemanticGraphEncoder(width=8, num_relations=4, depth=1)
    nodes = torch.randn(2, 3, 8, requires_grad=True)
    edges = torch.tensor([[[0, 1], [1, 2]], [[0, 2], [2, 1]]])
    relations = torch.tensor([[1, 2], [3, 0]])
    loss = semantic_relation_prediction_loss(encoder, nodes, edges, relations)
    assert torch.isfinite(loss)
    loss.backward()
    assert encoder.relation_predictor[0].weight.grad is not None
    assert nodes.grad is not None


def test_semantic_relation_prediction_loss_ignores_masked_edges():
    from core24k.training.cognition import semantic_relation_prediction_loss

    encoder = NativeSemanticGraphEncoder(width=8, num_relations=4, depth=1)
    nodes = torch.randn(1, 3, 8)
    edges = torch.tensor([[[0, 1], [1, 2]]])
    relations = torch.tensor([[1, 99]])
    loss = semantic_relation_prediction_loss(
        encoder, nodes, edges, relations,
        edge_mask=torch.tensor([[True, False]]),
    )
    assert torch.isfinite(loss)


def test_semantic_event_transition_loss_learns_next_event_state():
    from core24k.training.cognition import semantic_event_transition_loss

    encoder = NativeSemanticGraphEncoder(width=8, num_relations=4, depth=1)
    nodes = torch.randn(1, 3, 8, requires_grad=True)
    edges = torch.tensor([[[0, 1], [1, 2]]])
    relations = torch.tensor([[1, 2]])
    mask = torch.tensor([[True, False]])
    loss = semantic_event_transition_loss(encoder, nodes, edges, relations, mask)
    assert torch.isfinite(loss)
    loss.backward()
    assert encoder.event_transition_predictor[0].weight.grad is not None
    assert nodes.grad is not None


def test_semantic_event_transition_loss_rejects_empty_transition_mask():
    from core24k.training.cognition import semantic_event_transition_loss

    encoder = NativeSemanticGraphEncoder(width=8, num_relations=4, depth=1)
    with pytest.raises(ValueError, match="at least one marked transition"):
        semantic_event_transition_loss(
            encoder, torch.randn(1, 2, 8), torch.tensor([[[0, 1]]]),
            torch.tensor([[1]]), torch.tensor([[False]]),
        )
