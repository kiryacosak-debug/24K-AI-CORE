import pytest
import torch

from core24k.training.cognition import adaptive_video_transition_loss


def test_adaptive_video_loss_weights_harder_examples_more():
    observed = torch.zeros(3, 2, 4)
    predicted = torch.stack((
        torch.zeros(2, 4),
        torch.ones(2, 4),
        torch.full((2, 4), 4.0),
    ))
    loss, weights, errors = adaptive_video_transition_loss(predicted, observed)
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert errors[0] < errors[1] < errors[2]
    assert weights[0] < weights[1] < weights[2]
    assert torch.allclose(weights.mean(), torch.tensor(1.0), atol=1e-6)
    assert weights.min() >= 0.5 and weights.max() <= 2.0


def test_adaptive_video_loss_rejects_bad_shapes_and_non_finite_values():
    with pytest.raises(ValueError, match="matching"):
        adaptive_video_transition_loss(torch.zeros(2, 3, 4), torch.zeros(2, 2, 4))
    bad = torch.zeros(2, 3, 4)
    bad[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        adaptive_video_transition_loss(bad, torch.zeros_like(bad))
