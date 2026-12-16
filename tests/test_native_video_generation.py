import torch

from core24k.models.video_generator import NativeVideoGenerator
from core24k.training.native_video_generation import native_video_training_loss


def tiny_video_model():
    return NativeVideoGenerator(
        vocab_size=300, latent_channels=4,
        text_width=16, text_depth=1, text_heads=2,
        context_dim=16, max_sequence_length=16,
        video_width=16, video_depth=1, video_heads=2,
        video_patch_size=2, vae_base_channels=8,
    )


def test_native_video_generator_decodes_prompt_conditioned_rgb_clip():
    model = tiny_video_model().eval()
    tokens = torch.tensor([[1, 2, 3]], dtype=torch.long)
    result = model.generate(
        tokens, frames=2, height=32, width=32, steps=1,
        generator=torch.Generator().manual_seed(7),
    )
    assert result.shape == (1, 2, 3, 32, 32)
    assert torch.isfinite(result).all()
    assert result.min() >= -1 and result.max() <= 1


def test_native_video_training_connects_text_and_temporal_flow_gradients():
    model = tiny_video_model()
    clips = torch.rand(1, 2, 3, 32, 32) * 2 - 1
    tokens = torch.tensor([[1, 2, 3]], dtype=torch.long)
    result = native_video_training_loss(model, clips, tokens)
    result.flow.total.backward()
    assert result.latent_shape == (1, 4, 2, 4, 4)
    assert model.text_encoder.context_projection[0].weight.grad is not None
    assert model.video_flow.patch_embed.weight.grad is not None
    assert model.autoencoder.to_statistics.weight.grad is None
