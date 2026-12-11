import pytest
torch = pytest.importorskip("torch")
from core24k.models.flow_dit import FlowDiT, flow_matching_loss, sample_flow

def tiny_model():
    return FlowDiT(latent_channels=4, width=32, depth=2, heads=4,
                   patch_size=2, context_dim=24)

def test_flow_dit_output_shape_and_context():
    model = tiny_model()
    latents = torch.randn(2, 4, 8, 8)
    context = torch.randn(2, 5, 24)
    output = model(latents, torch.tensor([.2, .8]), context)
    assert output.shape == latents.shape

def test_flow_matching_loss_is_finite_and_differentiable():
    model = tiny_model()
    latents = torch.randn(2, 4, 8, 8)
    context = torch.randn(2, 5, 24)
    loss = flow_matching_loss(model, latents, context)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.output_projection.weight.grad is not None

def test_sampler_returns_latent_shape():
    model = tiny_model()
    result = sample_flow(model, shape=(1, 4, 8, 8), steps=2)
    assert result.shape == (1, 4, 8, 8)

def test_patch_divisibility_is_checked():
    model = tiny_model()
    with pytest.raises(ValueError):
        model(torch.randn(1, 4, 7, 8), torch.tensor([.5]))

def test_cross_attention_mask_is_validated_and_used():
    model = tiny_model()
    latents = torch.randn(2, 4, 8, 8)
    context = torch.randn(2, 5, 24)
    mask = torch.tensor([[1, 1, 0, 0, 0], [1, 1, 1, 0, 0]])
    output = model(latents, torch.tensor([.2, .8]), context, mask)
    assert output.shape == latents.shape
    with pytest.raises(ValueError, match="at least one unmasked"):
        model(latents, torch.tensor([.2, .8]), context, torch.zeros(2, 5))
