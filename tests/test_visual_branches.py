from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from core24k.models.flow_dit import FlowDiT, flow_matching_loss


def test_visual_branches_are_trainable_and_zero_gated() -> None:
    model = FlowDiT(latent_channels=4, width=32, depth=2, heads=4, patch_size=2,
                    context_dim=12, visual_context_dims={"identity": 8, "pose": 6,
                                                         "depth": 2, "edit": 1})
    assert set(model.visual_projections) == {"identity", "pose", "depth", "edit"}
    assert all(float(block.visual_gates[name].detach()) == 0.0
               for block in model.blocks for name in block.visual_gates)


def test_visual_conditioning_forward_and_gradients() -> None:
    model = FlowDiT(latent_channels=4, width=32, depth=2, heads=4, patch_size=2,
                    context_dim=12, visual_context_dims={"identity": 8, "pose": 6})
    latents = torch.randn(2, 4, 8, 8)
    text = torch.randn(2, 5, 12)
    visuals = {"identity": torch.randn(2, 3, 8), "pose": torch.randn(2, 7, 6)}
    loss = flow_matching_loss(model, latents, text, visual_contexts=visuals)
    loss.backward()
    assert model.visual_projections["identity"].weight.grad is not None
    assert model.blocks[0].visual_attentions["pose"].in_proj_weight.grad is not None


def test_unconfigured_visual_branch_is_rejected() -> None:
    model = FlowDiT(latent_channels=4, width=32, depth=1, heads=4, patch_size=2,
                    context_dim=12)
    with pytest.raises(ValueError, match="unconfigured"):
        model(torch.randn(1, 4, 8, 8), torch.ones(1),
              visual_contexts={"identity": torch.randn(1, 2, 12)})


def test_visual_mask_shape_is_checked() -> None:
    model = FlowDiT(latent_channels=4, width=32, depth=1, heads=4, patch_size=2,
                    context_dim=12, visual_context_dims={"pose": 6})
    with pytest.raises(ValueError, match="mask"):
        model(torch.randn(1, 4, 8, 8), torch.ones(1),
              visual_contexts={"pose": torch.randn(1, 3, 6)},
              visual_masks={"pose": torch.ones(1, 2, dtype=torch.bool)})
