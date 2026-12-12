import pytest
import torch

from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.training.cognition import cognitive_training_loss
from core24k.training.cognitive_loop import CognitiveTrainingConfig, train_cognitive_epoch


def make_model():
    torch.manual_seed(52)
    return NativeCognitiveCore(
        vocab_size=280, width=32, depth=1, heads=4,
        max_sequence_length=24, num_actions=4, pad_token_id=256,
        semantic_relation_types=8,
    )


def batch():
    return {
        "input_ids": torch.tensor([[257, 10, 11, 258]]),
        "semantic_node_features": torch.randn(1, 3, 32),
        "semantic_edge_index": torch.tensor([[[0, 1], [1, 2]]]),
        "semantic_relation_ids": torch.tensor([[2, 5]]),
        "memory_keys": torch.randn(1, 2, 32),
        "memory_values": torch.randn(1, 2, 32),
        "memory_mask": torch.tensor([[True, True]]),
        "semantic_memory_target_indices": torch.tensor([[0, 1, -100]]),
    }


def test_semantic_events_learn_to_retrieve_their_supervised_episodes():
    model = make_model()
    data = batch()
    output = model(
        data["input_ids"],
        semantic_node_features=data["semantic_node_features"],
        semantic_edge_index=data["semantic_edge_index"],
        semantic_relation_ids=data["semantic_relation_ids"],
        memory_keys=data["memory_keys"], memory_values=data["memory_values"],
        memory_mask=data["memory_mask"],
    )
    assert output.semantic_memory_attention.shape == (1, 3, 2)
    losses = cognitive_training_loss(model, data, semantic_memory_retrieval_weight=1.0)
    assert losses["semantic_memory_retrieval_loss"] > 0
    losses["loss"].backward()
    assert model.semantic_memory_attention.in_proj_weight.grad is not None
    assert torch.isfinite(model.semantic_memory_attention.in_proj_weight.grad).all()


def test_semantic_memory_targets_reject_masked_slots():
    model = make_model()
    data = batch()
    data["memory_mask"] = torch.tensor([[True, False]])
    data["semantic_memory_target_indices"] = torch.tensor([[0, 1, -100]])
    with pytest.raises(ValueError, match="valid, unmasked"):
        cognitive_training_loss(model, data)


def test_epoch_trainer_exposes_semantic_memory_retrieval_loss():
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    metrics = train_cognitive_epoch(
        model, [batch()], optimizer, device=torch.device("cpu"),
        config=CognitiveTrainingConfig(semantic_memory_retrieval_weight=1.0),
    )
    assert metrics["semantic_memory_retrieval_loss"] > 0
