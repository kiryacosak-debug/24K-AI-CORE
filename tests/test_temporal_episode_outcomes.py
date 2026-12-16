import torch

from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.training.cognition import cognitive_training_loss


def _video_model():
    torch.manual_seed(2412)
    return NativeCognitiveCore(
        vocab_size=32, width=16, depth=1, heads=4,
        max_sequence_length=32, num_actions=3,
    )


def _batch(mask):
    return {
        "input_ids": torch.tensor([[1, 4, 7, 2], [1, 3, 5, 2]]),
        "video_clip": torch.rand(2, 3, 4, 16, 16),
        "action_outcome_value_targets": torch.tensor([0.85, -0.65]),
        "action_outcome_value_mask": torch.tensor(mask, dtype=torch.bool),
    }


def test_video_episode_predicts_its_verified_outcome_from_temporal_features():
    model = _video_model()
    batch = _batch([True, True])
    output = model(batch["input_ids"], video_clips=batch["video_clip"])
    assert output.video_frame_embeddings is not None
    assert output.predicted_video_outcomes is not None
    assert output.predicted_video_outcomes.shape == (2,)
    metrics = cognitive_training_loss(model, batch, action_outcome_baseline_weight=0.8)
    assert metrics["video_outcome_prediction_loss"].item() > 0
    metrics["loss"].backward()
    gradients = [p.grad for p in model.video_outcome_head.parameters() if p.grad is not None]
    assert gradients and any(torch.count_nonzero(g).item() for g in gradients)
    encoder_gradients = [p.grad for p in model.video_encoder.parameters() if p.grad is not None]
    assert encoder_gradients and any(torch.count_nonzero(g).item() for g in encoder_gradients)


def test_video_outcome_head_ignores_unverified_episode_feedback():
    model = _video_model()
    batch = _batch([False, False])
    metrics = cognitive_training_loss(model, batch, action_outcome_baseline_weight=0.8)
    assert metrics["video_outcome_prediction_loss"].item() == 0.0
