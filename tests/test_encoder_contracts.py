from types import SimpleNamespace

import pytest

from core24k.encoders.contracts import LatentSpec
from core24k.encoders.diffusers_vae import DiffusersAutoencoderAdapter
from core24k.encoders.hf_text import HuggingFaceTextEncoderAdapter


def test_latent_spec_rejects_mismatched_fingerprints():
    a = LatentSpec("sdxl-vae", "rev-a", 4, 8, 0.13025)
    b = LatentSpec("sana-dcae", "rev-b", 32, 32, 0.41407)
    with pytest.raises(ValueError, match="incompatible latent spaces"):
        a.assert_compatible(b)


def test_diffusers_adapter_derives_downsample_factor_and_scale():
    model = SimpleNamespace(config=SimpleNamespace(
        latent_channels=4, scaling_factor=0.13025,
        block_out_channels=[128, 256, 512, 512],
    ))
    adapter = DiffusersAutoencoderAdapter(model, family="test-vae", revision="abc")
    assert adapter.spec.latent_channels == 4
    assert adapter.spec.downsample_factor == 8
    assert adapter.spec.scaling_factor == pytest.approx(0.13025)


def test_text_adapter_requires_attention_mask_and_checks_shapes():
    class Tokenizer:
        def __call__(self, prompts, **kwargs):
            return {"input_ids": FakeTensor((len(prompts), 3)), "attention_mask": FakeTensor((len(prompts), 3))}
    class FakeTensor:
        def __init__(self, shape): self.shape = shape
        @property
        def ndim(self): return len(self.shape)
        def to(self, device): return self
    class Model:
        config = SimpleNamespace(hidden_size=12)
        def parameters(self): return iter(())
        def __call__(self, **kwargs):
            return SimpleNamespace(last_hidden_state=FakeTensor((kwargs["input_ids"].shape[0], 3, 12)))
    adapter = HuggingFaceTextEncoderAdapter(Tokenizer(), Model(), encoder_id="test", revision="r1")
    encoded = adapter.encode(["a test"])
    assert encoded.context_dim == 12
    assert encoded.hidden_states.shape == (1, 3, 12)
