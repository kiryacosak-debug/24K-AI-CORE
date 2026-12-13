import torch

from core24k.models.image_generator import NativeImageGenerator
from core24k.training.native_image_generation import (
    native_image_training_loss, train_native_image_step,
)


def make_model():
    return NativeImageGenerator(
        vocab_size=300, latent_channels=4,
        text_width=32, text_depth=1, text_heads=4, context_dim=32,
        max_sequence_length=16, flow_width=32, flow_depth=1,
        flow_heads=4, flow_patch_size=2, vae_base_channels=16,
        pad_token_id=256,
    )


def test_native_image_generator_runs_text_to_rgb_without_external_model():
    model = make_model().eval()
    ids = torch.tensor([[257, 12, 13, 258]])
    result = model.generate(ids, height=32, width=48, steps=2,
                            generator=torch.Generator().manual_seed(24))
    assert result.shape == (1, 3, 32, 48)
    assert torch.isfinite(result).all()
    assert result.min() >= -1 and result.max() <= 1


def test_native_image_training_connects_prompt_encoder_to_flow_backbone():
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    images = torch.rand(1, 3, 32, 32) * 2 - 1
    ids = torch.tensor([[257, 15, 16, 258]])
    before = model.text_encoder.context_projection[0].weight.detach().clone()
    result = train_native_image_step(model, optimizer, images, ids)
    assert result.latent_shape == (1, 4, 4, 4)
    assert torch.isfinite(result.flow.total)
    assert not torch.equal(before, model.text_encoder.context_projection[0].weight)


def test_native_image_training_freezes_vae_by_default():
    model = make_model()
    images = torch.rand(1, 3, 32, 32) * 2 - 1
    ids = torch.tensor([[257, 15, 258]])
    result = native_image_training_loss(model, images, ids)
    result.flow.total.backward()
    assert all(parameter.grad is None for parameter in model.autoencoder.parameters())
    assert any(parameter.grad is not None for parameter in model.flow.parameters())
    assert any(parameter.grad is not None for parameter in model.text_encoder.parameters())
