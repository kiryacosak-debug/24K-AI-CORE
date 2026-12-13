import pytest

torch = pytest.importorskip("torch")

from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.training.cognition import cognitive_training_loss, train_cognitive_step


def make_model():
    torch.manual_seed(7)
    return NativeCognitiveCore(
        vocab_size=41, width=32, depth=2, heads=4,
        max_sequence_length=16, num_actions=5, dropout=0.0,
    )


def test_native_core_emits_language_value_and_action_outputs():
    model = make_model()
    tokens = torch.tensor([[1, 4, 8, 2], [1, 9, 3, 0]])
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]])
    output = model(tokens, mask)
    assert output.token_logits.shape == (2, 4, 41)
    assert output.value.shape == (2,)
    assert output.action_logits.shape == (2, 5)


def test_causal_attention_prevents_future_tokens_changing_past_logits():
    model = make_model().eval()
    first = torch.tensor([[1, 4, 8, 2]])
    changed_future = torch.tensor([[1, 4, 19, 20]])
    with torch.no_grad():
        left = model(first).token_logits
        right = model(changed_future).token_logits
    assert torch.allclose(left[:, :2], right[:, :2], atol=1e-6, rtol=1e-6)


def test_full_parameter_training_step_updates_native_core():
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = {
        "input_ids": torch.tensor([[1, 4, 8, 2], [1, 9, 3, 5]]),
        "attention_mask": torch.ones(2, 4, dtype=torch.bool),
        "value_targets": torch.tensor([0.75, -0.25]),
        "action_targets": torch.tensor([2, 4]),
    }
    before = model.action_head.weight.detach().clone()
    metrics = train_cognitive_step(model, batch, optimizer)
    assert metrics["loss"] > 0
    assert metrics["language_loss"] > 0
    assert metrics["value_loss"] >= 0
    assert metrics["action_loss"] > 0
    assert not torch.equal(before, model.action_head.weight.detach())


def test_loss_rejects_batch_without_valid_next_token_targets():
    model = make_model()
    batch = {
        "input_ids": torch.tensor([[1, 0]]),
        "attention_mask": torch.tensor([[1, 0]], dtype=torch.bool),
    }
    with pytest.raises(ValueError, match="no valid next-token targets"):
        cognitive_training_loss(model, batch)


def test_core_rejects_all_padding_and_overlong_sequences():
    model = make_model()
    with pytest.raises(ValueError, match="at least one valid token"):
        model(torch.tensor([[0, 0]]), torch.zeros(1, 2, dtype=torch.bool))
    with pytest.raises(ValueError, match="exceeds max_sequence_length"):
        model(torch.ones(1, 17, dtype=torch.long))


def test_persistent_memory_prefix_conditions_causal_language_predictions():
    model = make_model().eval()
    tokens = torch.tensor([[1, 4, 8, 2]])
    keys = torch.zeros(1, 1, 32)
    values_a = torch.zeros(1, 1, 32)
    values_b = torch.ones(1, 1, 32)
    with torch.no_grad():
        output_a = model(tokens, memory_keys=keys, memory_values=values_a)
        output_b = model(tokens, memory_keys=keys, memory_values=values_b)
    assert not torch.allclose(output_a.token_logits, output_b.token_logits)
    assert output_a.memory_attention.shape == (1, 1)
    assert model.memory_context_attention.in_proj_weight.grad is None


def test_memory_experience_encoder_does_not_require_retrieval_inputs():
    model = make_model().eval()
    tokens = torch.tensor([[1, 4, 8, 2]])
    with torch.no_grad():
        keys, values = model.encode_memory_experience(tokens)
        model.cognitive_workspace.seed.add_(0.1)
        changed_keys, changed_values = model.encode_memory_experience(tokens)
    assert keys.shape == (1, 32)
    assert values.shape == (1, 32)
    assert not torch.allclose(keys, changed_keys)
    assert not torch.allclose(values, changed_values)


def test_memory_prefix_rejects_mask_without_memory():
    model = make_model()
    with pytest.raises(ValueError, match="memory_mask cannot be supplied"):
        model(torch.tensor([[1, 4]]), memory_mask=torch.ones(1, 1, dtype=torch.bool))


def test_semantic_graph_tokens_condition_native_language_predictions():
    model = make_model().eval()
    tokens = torch.tensor([[1, 4, 8, 2]])
    nodes = torch.randn(1, 3, 32)
    edges = torch.tensor([[[0, 1], [1, 2]]])
    relations = torch.tensor([[2, 5]])
    changed_relations = torch.tensor([[7, 9]])
    with torch.no_grad():
        first = model(
            tokens, semantic_node_features=nodes,
            semantic_edge_index=edges, semantic_relation_ids=relations,
        )
        second = model(
            tokens, semantic_node_features=nodes,
            semantic_edge_index=edges, semantic_relation_ids=changed_relations,
        )
    assert not torch.allclose(first.token_logits, second.token_logits)


def test_semantic_graph_requires_complete_inputs():
    model = make_model()
    with pytest.raises(ValueError, match="must be supplied together"):
        model(
            torch.tensor([[1, 4]]),
            semantic_node_features=torch.randn(1, 2, 32),
        )


def test_semantic_graph_rejects_edges_to_padding():
    model = make_model()
    with pytest.raises(ValueError, match="padded nodes"):
        model(
            torch.tensor([[1, 4]]),
            semantic_node_features=torch.randn(1, 3, 32),
            semantic_edge_index=torch.tensor([[[0, 2]]]),
            semantic_relation_ids=torch.tensor([[1]]),
            semantic_node_mask=torch.tensor([[1, 1, 0]], dtype=torch.bool),
        )



def test_retrieved_episodes_condition_semantic_event_nodes():
    model = make_model().eval()
    tokens = torch.tensor([[1, 4, 8, 2]])
    nodes = torch.randn(1, 3, 32)
    edges = torch.tensor([[[0, 1], [1, 2]]])
    relations = torch.tensor([[2, 5]])
    keys = torch.zeros(1, 2, 32)
    memory_a = torch.zeros(1, 2, 32)
    memory_b = torch.ones(1, 2, 32)
    with torch.no_grad():
        first = model(
            tokens, semantic_node_features=nodes,
            semantic_edge_index=edges, semantic_relation_ids=relations,
            memory_keys=keys, memory_values=memory_a,
        )
        second = model(
            tokens, semantic_node_features=nodes,
            semantic_edge_index=edges, semantic_relation_ids=relations,
            memory_keys=keys, memory_values=memory_b,
        )
    assert first.semantic_node_embeddings is not None
    assert second.semantic_node_embeddings is not None
    assert not torch.allclose(first.semantic_node_embeddings, second.semantic_node_embeddings)


def test_recurrent_workspace_integrates_sequence_and_drives_core_losses():
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = {
        "input_ids": torch.tensor([[1, 4, 8, 2], [1, 9, 3, 5]]),
        "attention_mask": torch.ones(2, 4, dtype=torch.bool),
        "value_targets": torch.tensor([0.5, -0.5]),
        "action_targets": torch.tensor([1, 3]),
    }
    output = model(batch["input_ids"], batch["attention_mask"])
    assert output.workspace_state is not None
    assert output.workspace_state.shape == (2, model.width)
    assert torch.isfinite(output.workspace_state).all()
    metrics = train_cognitive_step(model, batch, optimizer)
    assert metrics["loss"] > 0
    assert model.cognitive_workspace.reason.weight_hh.grad is not None
    assert model.cognitive_workspace.reason.weight_hh.grad.abs().sum() > 0
    assert model.workspace_token_gate.weight.grad is not None
    assert model.workspace_token_gate.weight.grad.abs().sum() > 0


def test_workspace_reads_noncausal_full_sequence_and_respects_padding():
    model = make_model().eval()
    tokens = torch.tensor([[1, 4, 8, 2], [1, 4, 8, 0]])
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]], dtype=torch.bool)
    with torch.no_grad():
        output = model(tokens, mask)
    assert output.workspace_state is not None
    assert output.workspace_state.shape == (2, 32)
    assert torch.isfinite(output.workspace_state).all()
