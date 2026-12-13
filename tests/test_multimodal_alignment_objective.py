import pytest
torch = pytest.importorskip("torch")

from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.training.cognition import cognitive_training_loss, train_cognitive_step


def model():
    return NativeCognitiveCore(
        vocab_size=48, width=32, depth=1, heads=4, max_sequence_length=64,
        num_actions=3, visual_input_dims={"image": 3},
        image_patch_size=8, max_image_patches=4,
    )


def batch():
    return {
        "input_ids": torch.tensor([[1, 4, 2], [1, 5, 2]]),
        "attention_mask": torch.ones(2, 3, dtype=torch.bool),
        "action_targets": torch.tensor([0, 1]),
        "value_targets": torch.tensor([.2, .8]),
        "visual_image": torch.rand(2, 3, 16, 16),
    }


def test_paired_contrastive_loss_updates_one_shared_multimodal_projection():
    core = model()
    optimizer = torch.optim.AdamW(core.parameters(), lr=1e-3)
    before = [parameter.detach().clone() for parameter in core.shared_modal_projection.parameters()]
    metrics = train_cognitive_step(core, batch(), optimizer, alignment_weight=0.5)
    assert metrics["alignment_loss"] > 0
    assert any(
        not torch.equal(old, new.detach())
        for old, new in zip(before, core.shared_modal_projection.parameters())
    )


def test_alignment_loss_requires_paired_visual_inputs_and_multiple_examples():
    core = model()
    text_only = {key: value for key, value in batch().items() if not key.startswith("visual_")}
    with pytest.raises(ValueError, match="paired visual inputs"):
        cognitive_training_loss(core, text_only, alignment_weight=1.0)
    one = {key: value[:1] for key, value in batch().items()}
    with pytest.raises(ValueError, match="batch size >= 2"):
        cognitive_training_loss(core, one, alignment_weight=1.0)


def test_alignment_logits_are_batchwise_pair_scores():
    output = model()(batch()["input_ids"], visual_inputs={"image": batch()["visual_image"]})
    assert output.alignment_logits.shape == (2, 2)


def test_text_and_video_are_aligned_in_the_same_shared_space():
    core = model()
    inputs = batch()
    inputs["video_clip"] = torch.rand(2, 3, 4, 16, 16)
    output = core(inputs["input_ids"], video_clips=inputs["video_clip"])
    assert output.text_video_alignment_logits.shape == (2, 2)
    optimizer = torch.optim.AdamW(core.parameters(), lr=1e-3)
    metrics = train_cognitive_step(core, inputs, optimizer)
    assert metrics["cross_modal_alignment_loss"] > 0
    assert any(
        parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
        and bool(parameter.grad.abs().sum() > 0)
        for parameter in core.shared_modal_projection.parameters()
    )


def test_image_video_and_text_video_share_the_same_projection():
    core = model()
    inputs = batch()
    inputs["video_clip"] = torch.rand(2, 3, 4, 16, 16)
    output = core(
        inputs["input_ids"],
        images=inputs["visual_image"],
        video_clips=inputs["video_clip"],
    )
    assert output.alignment_logits.shape == (2, 2)
    assert output.image_video_alignment_logits.shape == (2, 2)
    assert output.text_video_alignment_logits.shape == (2, 2)
