import torch
import pytest

from core24k.models.latent_autoencoder import NativeLatentAutoencoder
from core24k.training.latent_autoencoder import (
    latent_autoencoder_loss, train_latent_autoencoder_step,
)


def make_model():
    return NativeLatentAutoencoder(latent_channels=4, base_channels=16)


def test_native_autoencoder_encodes_and_decodes_eightfold_latents():
    model = make_model()
    images = torch.rand(2, 3, 64, 80) * 2 - 1
    output = model(images, sample=False)
    assert output.latents.shape == (2, 4, 8, 10)
    assert output.reconstruction.shape == images.shape
    assert torch.isfinite(output.reconstruction).all()


def test_native_autoencoder_training_updates_encoder_and_decoder():
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    images = torch.rand(2, 3, 64, 64) * 2 - 1
    before = model.to_statistics.weight.detach().clone()
    losses = train_latent_autoencoder_step(model, optimizer, images)
    assert torch.isfinite(losses.total)
    assert losses.reconstruction.item() >= 0
    assert losses.kl.item() >= 0
    assert losses.multiscale.item() >= 0
    assert losses.detail.item() >= 0
    assert not torch.equal(before, model.to_statistics.weight)


def test_multiscale_detail_loss_supports_full_body_and_closeup_sized_inputs():
    model = make_model()
    for height, width in ((64, 64), (128, 64), (64, 128)):
        images = torch.rand(1, 3, height, width) * 2 - 1
        losses = latent_autoencoder_loss(model, images, sample=False)
        assert all(torch.isfinite(value) for value in (
            losses.total, losses.reconstruction, losses.multiscale, losses.detail
        ))


def test_multiscale_loss_rejects_invalid_weights():
    model = make_model()
    images = torch.rand(1, 3, 64, 64) * 2 - 1
    with pytest.raises(ValueError, match="scale_weights"):
        latent_autoencoder_loss(model, images, scale_weights=(1.0, 0.0))


def test_autoencoder_rejects_non_multiple_of_eight_image_dimensions():
    with pytest.raises(ValueError, match="divisible by eight"):
        make_model().encode(torch.zeros(1, 3, 62, 64))


def test_autoencoder_rejects_wrong_image_range():
    with pytest.raises(ValueError, match="normalized"):
        make_model().encode(torch.ones(1, 3, 64, 64) * 2)
