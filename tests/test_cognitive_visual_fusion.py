import pytest
torch = pytest.importorskip("torch")

from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.training.cognition import train_cognitive_step


def make_model(**kwargs):
    torch.manual_seed(7)
    max_length = kwargs.pop("max_sequence_length", 32)
    return NativeCognitiveCore(
        vocab_size=41, width=32, depth=2, heads=4,
        max_sequence_length=max_length, num_actions=5, dropout=0.0, **kwargs,
    )


def test_visual_tokens_condition_language_value_and_action_outputs():
    model = make_model(visual_input_dims={"identity": 16, "pose": 3, "depth": 1, "edit": 1})
    tokens = torch.tensor([[1, 4, 8, 2], [1, 9, 3, 5]])
    visual = {
        "identity": torch.randn(2, 16),
        "pose": torch.tensor([[[.5, .2, .9], [.3, .7, .01]]] * 2),
        "depth": torch.rand(2, 1, 16, 16),
        "edit": torch.rand(2, 1, 16, 16),
    }
    output = model(tokens, visual_inputs=visual)
    assert output.token_logits.shape == (2, 4, 41)
    assert output.value.shape == (2,)
    assert output.action_logits.shape == (2, 5)


def test_visual_conditioning_is_trainable_through_the_shared_objectives():
    model = make_model(visual_input_dims={"identity": 16, "pose": 3})
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = {
        "input_ids": torch.tensor([[1, 4, 8, 2], [1, 9, 3, 5]]),
        "visual_identity": torch.randn(2, 16),
        "visual_pose": torch.tensor([[[.5, .2, .9], [.3, .7, .8]]] * 2),
        "value_targets": torch.tensor([.75, .25]),
        "action_targets": torch.tensor([2, 4]),
    }
    before = model.visual_tokenizer.encoders["identity"].network[1].weight.detach().clone()
    metrics = train_cognitive_step(model, batch, optimizer)
    assert metrics["loss"] > 0
    assert not torch.equal(before, model.visual_tokenizer.encoders["identity"].network[1].weight.detach())


def test_unconfigured_visual_inputs_fail_closed_and_visual_length_is_bounded():
    model = make_model()
    with pytest.raises(ValueError, match="no visual branches"):
        model(torch.tensor([[1, 2]]), visual_inputs={"identity": torch.randn(1, 16)})
    visual_model = make_model(max_sequence_length=2, visual_input_dims={"identity": 16})
    with pytest.raises(ValueError, match="combined visual and text"):
        visual_model(torch.tensor([[1, 2]]), visual_inputs={"identity": torch.randn(1, 16)})


def test_visual_conditioning_rejects_batch_mismatch():
    model = make_model(visual_input_dims={"identity": 16})
    with pytest.raises(ValueError, match="batch size"):
        model(torch.tensor([[1, 2], [1, 3]]), visual_inputs={"identity": torch.randn(1, 16)})


def test_text_only_path_remains_compatible():
    model = make_model().eval()
    output = model(torch.tensor([[1, 4, 8, 2]]))
    assert output.token_logits.shape == (1, 4, 41)
