import pytest

torch = pytest.importorskip("torch")

from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.training.cognition import cognitive_training_loss


def test_verified_concepts_ground_text_image_and_video_with_native_gradients():
    core = NativeCognitiveCore(
        vocab_size=32, width=32, depth=1, heads=4, max_sequence_length=16,
        num_actions=3, image_patch_size=16, max_image_patches=4,
        semantic_relation_types=4,
    )
    batch = {
        "input_ids": torch.tensor([[1, 4, 5, 2], [1, 6, 7, 2]]),
        "attention_mask": torch.ones(2, 4, dtype=torch.bool),
        "images": torch.rand(2, 3, 32, 32),
        "video_clip": torch.rand(2, 3, 2, 32, 32),
        "semantic_node_features": torch.rand(2, 2, 32),
        "semantic_edge_index": torch.tensor([[[0, 1]], [[0, 1]]]),
        "semantic_relation_ids": torch.zeros(2, 1, dtype=torch.long),
        "semantic_node_mask": torch.ones(2, 2, dtype=torch.bool),
        "semantic_edge_mask": torch.ones(2, 1, dtype=torch.bool),
        "semantic_alignment_targets": torch.tensor([[1., 0.], [0., 1.]]),
    }
    output = core(
        batch["input_ids"], attention_mask=batch["attention_mask"],
        images=batch["images"], video_clips=batch["video_clip"],
        semantic_node_features=batch["semantic_node_features"],
        semantic_edge_index=batch["semantic_edge_index"],
        semantic_relation_ids=batch["semantic_relation_ids"],
        semantic_node_mask=batch["semantic_node_mask"],
        semantic_edge_mask=batch["semantic_edge_mask"],
    )
    assert output.semantic_text_logits.shape == (2, 2)
    assert output.semantic_image_logits.shape == (2, 2)
    assert output.semantic_video_logits.shape == (2, 2)

    losses = cognitive_training_loss(core, batch)
    assert torch.isfinite(losses["semantic_grounding_loss"])
    assert losses["semantic_grounding_loss"] > 0
    losses["loss"].backward()
    assert core.shared_modal_projection[0].weight.grad is not None
    assert core.shared_modal_projection[0].weight.grad.abs().sum() > 0
    assert core.semantic_graph_encoder.relation_embedding.weight.grad is not None


def test_semantic_grounding_rejects_mismatched_target_shape():
    core = NativeCognitiveCore(
        vocab_size=16, width=16, depth=1, heads=4, max_sequence_length=8,
        num_actions=2, semantic_relation_types=2,
    )
    batch = {
        "input_ids": torch.tensor([[1, 3, 2], [1, 4, 2]]),
        "semantic_node_features": torch.rand(2, 2, 16),
        "semantic_edge_index": torch.tensor([[[0, 1]], [[0, 1]]]),
        "semantic_relation_ids": torch.zeros(2, 1, dtype=torch.long),
        "semantic_alignment_targets": torch.ones(2, 3),
    }
    with pytest.raises(ValueError, match="match \\[batch, semantic_nodes\\]"):
        cognitive_training_loss(core, batch)
