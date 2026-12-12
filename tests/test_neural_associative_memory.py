import pytest
torch = pytest.importorskip("torch")

from core24k.memory.neural import NeuralMemoryEntry, TenantNeuralMemoryStore
from core24k.models.cognitive_core import NativeCognitiveCore


def test_tenant_store_retrieves_only_owned_slots_and_ranks_by_similarity():
    store = TenantNeuralMemoryStore(width=4)
    store.add(NeuralMemoryEntry(
        "near", "tenant-a", torch.tensor([1., 0, 0, 0]),
        torch.tensor([0., 1, 0, 0]), "dataset-a", "cleared", True,
    ))
    store.add(NeuralMemoryEntry(
        "far", "tenant-a", torch.tensor([0., 1, 0, 0]),
        torch.tensor([1., 0, 0, 0]), "dataset-a", "cleared", True,
    ))
    store.add(NeuralMemoryEntry(
        "other-tenant", "tenant-b", torch.tensor([1., 0, 0, 0]),
        torch.tensor([1., 1, 0, 0]), "dataset-b", "cleared", True,
    ))
    result = store.retrieve(torch.tensor([.99, .01, 0, 0]), tenant_id="tenant-a", limit=2)
    assert result.entry_ids == ("near", "far")
    assert result.keys.shape == (1, 2, 4)
    assert result.mask.all()
    assert store.retrieve(torch.ones(4), tenant_id="tenant-c").entry_ids == ()


def test_neural_memory_requires_rights_unique_ids_and_finite_vectors():
    with pytest.raises(PermissionError, match="verified usage rights"):
        NeuralMemoryEntry("bad", "tenant", torch.ones(4), torch.ones(4), "src", "lic", False)
    store = TenantNeuralMemoryStore(4)
    entry = NeuralMemoryEntry("one", "tenant", torch.ones(4), torch.ones(4), "src", "lic", True)
    store.add(entry)
    with pytest.raises(ValueError, match="already exists"):
        store.add(entry)
    with pytest.raises(ValueError, match="finite"):
        NeuralMemoryEntry("nan", "tenant", torch.tensor([float("nan")]*4),
                          torch.ones(4), "src", "lic", True)


def test_core_reads_associative_memory_and_updates_action_path():
    model = NativeCognitiveCore(
        vocab_size=32, width=16, depth=1, heads=4, max_sequence_length=32,
        num_actions=3,
    )
    tokens = torch.tensor([[1, 4, 2], [1, 5, 2]])
    keys = torch.randn(2, 3, 16)
    values = torch.randn(2, 3, 16)
    mask = torch.tensor([[1, 1, 0], [1, 0, 0]], dtype=torch.bool)
    output = model(tokens, memory_keys=keys, memory_values=values, memory_mask=mask)
    assert output.memory_attention.shape == (2, 3)
    assert torch.allclose(output.memory_attention[0, 2], torch.tensor(0.0))
    assert torch.allclose(output.memory_attention[1, 1:], torch.zeros(2))
    assert torch.allclose(output.memory_attention.sum(dim=-1), torch.ones(2))
    loss = output.action_logits.sum() + output.value.sum()
    loss.backward()
    assert model.associative_memory.query.weight.grad is not None


def test_core_rejects_partial_or_invalid_memory_inputs():
    model = NativeCognitiveCore(
        vocab_size=16, width=16, depth=1, heads=4, max_sequence_length=16,
        num_actions=2,
    )
    tokens = torch.tensor([[1, 2]])
    with pytest.raises(ValueError, match="supplied together"):
        model(tokens, memory_keys=torch.ones(1, 2, 16))
    with pytest.raises(ValueError, match="at least one valid memory slot"):
        model(tokens, memory_keys=torch.ones(1, 2, 16),
              memory_values=torch.ones(1, 2, 16), memory_mask=torch.zeros(1, 2))
