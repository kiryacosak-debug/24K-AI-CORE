import pytest
torch = pytest.importorskip("torch")

from core24k.conditioning.tokenizers import RGBImageTokenizer
from core24k.models.cognitive_core import NativeCognitiveCore


def test_native_rgb_patch_tokenizer_emits_trainable_patch_tokens():
    tokenizer = RGBImageTokenizer(output_dim=32, patch_size=8, max_patches=16)
    image = torch.rand(2, 3, 32, 32, requires_grad=True)
    tokens = tokenizer(image)
    assert tokens.shape == (2, 16, 32)
    tokens.square().mean().backward()
    assert image.grad is not None
    assert tokenizer.projection.weight.grad is not None


def test_rgb_patch_tokenizer_rejects_bad_range_shape_and_patch_count():
    tokenizer = RGBImageTokenizer(output_dim=16, patch_size=8, max_patches=4)
    with pytest.raises(ValueError, match="normalized"):
        tokenizer(torch.full((1, 3, 16, 16), 2.0))
    with pytest.raises(ValueError, match="divisible"):
        tokenizer(torch.rand(1, 3, 15, 16))
    with pytest.raises(ValueError, match="max_patches"):
        tokenizer(torch.rand(1, 3, 24, 24))


def test_raw_rgb_tokens_are_fused_into_the_shared_cognitive_transformer():
    model = NativeCognitiveCore(
        vocab_size=64, width=32, depth=1, heads=4, max_sequence_length=128,
        num_actions=4, visual_input_dims={"image": 3}, image_patch_size=8,
        max_image_patches=16,
    )
    tokens = torch.tensor([[1, 4, 8, 2]])
    image = torch.rand(1, 3, 32, 32)
    output = model(tokens, visual_inputs={"image": image})
    assert output.token_logits.shape == (1, 4, 64)
    assert output.action_logits.shape == (1, 4)
    assert output.value.shape == (1,)
