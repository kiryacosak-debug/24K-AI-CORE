import torch

from core24k.models.image_generator import NativeImageGenerator
from core24k.training.native_image_generation import native_image_training_loss


def test_native_image_generator_uses_pose_and_edit_conditioning_branches():
    model = NativeImageGenerator(
        vocab_size=300, latent_channels=4,
        text_width=16, text_depth=1, text_heads=2,
        context_dim=16, max_sequence_length=16,
        flow_width=16, flow_depth=1, flow_heads=2,
        flow_patch_size=2, vae_base_channels=8,
        visual_context_dims={"pose": 8, "edit": 8},
        visual_input_dims={"pose": 3, "edit": 1},
    ).eval()
    tokens = torch.tensor([[1, 2, 3]], dtype=torch.long)
    visual = {
        "pose": torch.tensor([[[0.2, 0.3, 1.0], [0.7, 0.8, 0.9]]]),
        "edit": torch.rand(1, 1, 32, 32),
    }
    result = model.generate(
        tokens, height=32, width=32, steps=1,
        generator=torch.Generator().manual_seed(4), visual_inputs=visual,
    )
    assert result.shape == (1, 3, 32, 32)
    assert torch.isfinite(result).all()


def test_native_image_training_backpropagates_through_visual_conditioning():
    model = NativeImageGenerator(
        vocab_size=300, latent_channels=4,
        text_width=16, text_depth=1, text_heads=2,
        context_dim=16, max_sequence_length=16,
        flow_width=16, flow_depth=1, flow_heads=2,
        flow_patch_size=2, vae_base_channels=8,
        visual_context_dims={"pose": 8},
        visual_input_dims={"pose": 3},
    )
    images = torch.rand(1, 3, 32, 32) * 2 - 1
    tokens = torch.tensor([[1, 2, 3]], dtype=torch.long)
    pose = {"pose": torch.tensor([[[0.2, 0.3, 1.0], [0.7, 0.8, 0.9]]])}
    result = native_image_training_loss(model, images, tokens, visual_inputs=pose)
    result.flow.total.backward()
    assert model.flow.visual_tokenizer.encoders["pose"].projection[0].weight.grad is not None
    assert model.flow.visual_projections["pose"].weight.grad is not None


def test_native_image_edit_training_preserves_protected_source_regions():
    model = NativeImageGenerator(
        vocab_size=300, latent_channels=4,
        text_width=16, text_depth=1, text_heads=2,
        context_dim=16, max_sequence_length=16,
        flow_width=16, flow_depth=1, flow_heads=2,
        flow_patch_size=2, vae_base_channels=8,
    )
    target = torch.rand(1, 3, 32, 32) * 2 - 1
    source = torch.rand(1, 3, 32, 32) * 2 - 1
    preserve = torch.ones(1, 1, 32, 32)
    preserve[:, :, 8:24, 8:24] = 0
    tokens = torch.tensor([[1, 2, 3]], dtype=torch.long)
    result = native_image_training_loss(
        model, target, tokens, source_images=source,
        preserve_mask=preserve, preservation_weight=0.5,
    )
    result.flow.total.backward()
    assert result.flow.preservation > 0
    assert model.flow.output_projection.weight.grad is not None


def test_native_image_edit_generation_requires_mask_and_source_together():
    model = NativeImageGenerator(
        vocab_size=300, latent_channels=4,
        text_width=16, text_depth=1, text_heads=2,
        context_dim=16, max_sequence_length=16,
        flow_width=16, flow_depth=1, flow_heads=2,
        flow_patch_size=2, vae_base_channels=8,
    )
    tokens = torch.tensor([[1, 2, 3]], dtype=torch.long)
    try:
        model.generate(tokens, height=32, width=32, steps=1, source_image=torch.zeros(1, 3, 32, 32))
    except ValueError as error:
        assert "supplied together" in str(error)
    else:
        raise AssertionError("incomplete edit inputs must be rejected")
