import torch

from core24k.models.cognitive_core import NativeCognitiveCore


def _model():
    torch.manual_seed(41)
    return NativeCognitiveCore(
        vocab_size=32, width=16, depth=1, heads=4,
        max_sequence_length=32, num_actions=5,
    )


def _inputs(memory_values):
    return {
        "input_ids": torch.tensor([[1, 4, 7, 2]]),
        "memory_keys": torch.randn(1, 2, 16),
        "memory_values": memory_values,
        "memory_mask": torch.tensor([[True, True]]),
        "semantic_node_features": torch.randn(1, 3, 16),
        "semantic_edge_index": torch.tensor([[[0, 1], [1, 2]]]),
        "semantic_relation_ids": torch.tensor([[2, 3]]),
        "semantic_node_mask": torch.tensor([[True, True, True]]),
    }


def test_decision_heads_are_conditioned_on_episodic_memory_and_events():
    model = _model().eval()
    first = _inputs(torch.randn(1, 2, 16))
    second = {**first, "memory_values": first["memory_values"].flip(1) * 3.0}
    with torch.no_grad():
        out_a = model(**first)
        out_b = model(**second)
    assert out_a.decision_context_attention is not None
    assert out_a.decision_context_attention.shape == (1, 1, 5)
    assert not torch.allclose(out_a.action_logits, out_b.action_logits)
    assert not torch.allclose(out_a.value, out_b.value)


def test_decision_context_attention_receives_gradients():
    model = _model().train()
    batch = _inputs(torch.randn(1, 2, 16))
    output = model(**batch)
    loss = output.action_logits.square().mean() + output.value.square().mean()
    loss.backward()
    grads = [
        parameter.grad for parameter in model.decision_context_attention.parameters()
        if parameter.grad is not None
    ]
    assert grads
    assert all(torch.isfinite(grad).all() for grad in grads)
    assert any(torch.count_nonzero(grad).item() for grad in grads)

def test_verified_strategy_history_changes_neural_action_logits_and_is_support_weighted():
    model = _model().eval()
    tokens = torch.tensor([[1, 4, 7, 2]])
    neutral = torch.zeros(1, 5, 3)
    learned = neutral.clone()
    learned[0, 2] = torch.tensor([1.0, 0.0, 0.8])
    weak = neutral.clone()
    weak[0, 2] = torch.tensor([1.0, 0.0, 0.05])
    with torch.no_grad():
        baseline = model(tokens).action_logits
        supported = model(tokens, strategy_features=learned).action_logits
        low_support = model(tokens, strategy_features=weak).action_logits
    assert supported[0, 2] > baseline[0, 2]
    assert supported[0, 2] - baseline[0, 2] > low_support[0, 2] - baseline[0, 2]


def test_strategy_policy_gate_receives_training_gradient():
    model = _model().train()
    features = torch.zeros(1, 5, 3)
    features[0, 1] = torch.tensor([0.9, 0.1, 0.75])
    output = model(torch.tensor([[1, 4, 7, 2]]), strategy_features=features)
    output.action_logits.square().mean().backward()
    assert model.strategy_policy_gate.grad is not None
    assert torch.isfinite(model.strategy_policy_gate.grad)
    assert model.strategy_policy_gate.grad.abs().item() > 0
