import torch

from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.training.cognition import cognitive_training_loss


def test_observed_action_conditions_temporal_video_transition_learning():
    torch.manual_seed(2401)
    model = NativeCognitiveCore(
        vocab_size=32, width=16, depth=1, heads=4,
        max_sequence_length=32, num_actions=3,
    )
    batch = {
        "input_ids": torch.tensor([[1, 4, 7, 2], [1, 3, 5, 2]]),
        "video_clip": torch.rand(2, 3, 4, 16, 16),
        "action_targets": torch.tensor([0, 2]),
    }
    metrics = cognitive_training_loss(model, batch)
    assert metrics["video_action_transition_loss"].item() > 0
    metrics["loss"].backward()
    head_grads = [p.grad for p in model.video_action_transition_head.parameters()]
    action_grads = model.action_embeddings.weight.grad
    assert any(g is not None and torch.count_nonzero(g).item() for g in head_grads)
    assert action_grads is not None and torch.count_nonzero(action_grads).item() > 0


def test_action_conditioned_video_learning_is_zero_without_video():
    torch.manual_seed(2402)
    model = NativeCognitiveCore(
        vocab_size=32, width=16, depth=1, heads=4,
        max_sequence_length=32, num_actions=3,
    )
    batch = {
        "input_ids": torch.tensor([[1, 4, 7, 2]]),
        "action_targets": torch.tensor([1]),
    }
    metrics = cognitive_training_loss(model, batch)
    assert metrics["video_action_transition_loss"].item() == 0.0

def test_visual_consequence_trains_selected_action_counterfactual_forecast():
    torch.manual_seed(2403)
    model = NativeCognitiveCore(
        vocab_size=32, width=16, depth=1, heads=4,
        max_sequence_length=32, num_actions=3,
    )
    batch = {
        "input_ids": torch.tensor([[1, 4, 7, 2], [1, 3, 5, 2]]),
        "video_clip": torch.rand(2, 3, 4, 16, 16),
        "action_targets": torch.tensor([0, 2]),
    }
    metrics = cognitive_training_loss(model, batch)
    assert metrics["video_action_outcome_alignment_loss"].item() > 0
    metrics["loss"].backward()
    grads = [p.grad for p in model.action_outcome_predictor.parameters()]
    assert any(g is not None and torch.count_nonzero(g).item() for g in grads)
