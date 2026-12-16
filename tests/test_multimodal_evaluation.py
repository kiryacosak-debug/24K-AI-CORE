import pytest
torch = pytest.importorskip("torch")

from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.training.multimodal_evaluation import evaluate_visual_ablation


def test_visual_ablation_reports_paired_text_all_and_per_modality_metrics():
    model = NativeCognitiveCore(
        vocab_size=32, width=16, depth=1, heads=4, max_sequence_length=64,
        num_actions=3, visual_input_dims={"image": 3, "pose": 3},
        image_patch_size=8, max_image_patches=4,
    )
    batch = {
        "input_ids": torch.tensor([[1, 4, 2], [1, 5, 2]]),
        "attention_mask": torch.ones(2, 3, dtype=torch.bool),
        "action_targets": torch.tensor([0, 1]),
        "value_targets": torch.tensor([.2, .8]),
        "visual_image": torch.rand(2, 3, 16, 16),
        "visual_pose": torch.tensor([[[.2, .3, .9], [.7, .8, .8]]] * 2),
    }
    model.train()
    before = [parameter.detach().clone() for parameter in model.parameters()]
    report = evaluate_visual_ablation(model, [batch], device=torch.device("cpu"))
    assert report.text_only.mode == "text-only"
    assert report.all_modalities.mode == "all-modalities"
    assert {item.mode for item in report.per_modality} == {"image", "pose"}
    assert report.text_only.examples == report.all_modalities.examples == 2
    assert all(item.examples == 2 for item in report.per_modality)
    assert model.training
    assert all(torch.equal(old, new) for old, new in zip(before, model.parameters()))


def test_visual_ablation_requires_visual_inputs_and_valid_targets():
    model = NativeCognitiveCore(
        vocab_size=16, width=16, depth=1, heads=4, max_sequence_length=16,
        num_actions=2, visual_input_dims={"image": 3},
    )
    batch = {
        "input_ids": torch.tensor([[1, 2]]),
        "action_targets": torch.tensor([0]),
        "value_targets": torch.tensor([.5]),
    }
    with pytest.raises(ValueError, match="at least one visual branch"):
        evaluate_visual_ablation(model, [batch], device=torch.device("cpu"))
