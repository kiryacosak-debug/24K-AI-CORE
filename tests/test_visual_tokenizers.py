from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from core24k.conditioning.tokenizers import VisualConditionTokenizer


def test_visual_tokenizer_builds_all_four_modalities():
    tokenizer = VisualConditionTokenizer(
        {"identity": 16, "pose": 3, "depth": 1, "edit": 1},
        {"identity": 8, "pose": 6, "depth": 4, "edit": 4},
        spatial_patch_size=4,
    )
    contexts, masks = tokenizer({
        "identity": torch.randn(2, 16),
        "pose": torch.tensor([[[.5, .2, .9], [.3, .7, .01]]] * 2),
        "depth": torch.rand(2, 1, 16, 16),
        "edit": torch.rand(2, 1, 16, 16),
    })
    assert contexts["identity"].shape == (2, 1, 8)
    assert contexts["pose"].shape == (2, 2, 6)
    assert contexts["depth"].shape == (2, 16, 4)
    assert contexts["edit"].shape == (2, 16, 4)
    assert masks["pose"].tolist() == [[True, False], [True, False]]


def test_visual_tokenizer_rejects_bad_pose_and_spatial_shapes():
    tokenizer = VisualConditionTokenizer(
        {"pose": 3, "depth": 1}, {"pose": 8, "depth": 4}, spatial_patch_size=4
    )
    with pytest.raises(ValueError, match="normalized"):
        tokenizer({"pose": torch.tensor([[[1.5, .2, .9]]])})
    with pytest.raises(ValueError, match="divisible"):
        tokenizer({"depth": torch.rand(1, 1, 15, 16)})


def test_visual_tokenizer_unknown_branch_rejected():
    tokenizer = VisualConditionTokenizer({"identity": 8}, {"identity": 4})
    with pytest.raises(ValueError, match="unconfigured"):
        tokenizer({"face_pixels": torch.randn(1, 8)})
