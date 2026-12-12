import hashlib
import pytest

torch = pytest.importorskip("torch")

from core24k.encoders.contracts import LatentSpec, TextEncoding
from core24k.models.flow_dit import FlowDiT
from core24k.pipeline.compatibility import PipelineCompatibilitySpec
from core24k.pipeline.image import ImageGenerationPipeline

CHECKPOINT = hashlib.sha256(b"test-checkpoint").hexdigest()

class FakeVAE:
    spec = LatentSpec("fake", "r1", 4, 4, 1.0)
    def eval(self): return self
    def encode(self, images, *, sample_posterior=False):
        pooled = torch.nn.functional.avg_pool2d(images, 4)
        return torch.cat((pooled, torch.zeros_like(pooled[:, :1])), dim=1)
    def decode(self, latents):
        return latents[:, :3].repeat_interleave(4, 2).repeat_interleave(4, 3)

class FakeText:
    encoder_id = "fake-text"
    revision = "r1"
    tokenizer_id = "fake-tokenizer"
    tokenizer_revision = "r1"
    context_dim = 12
    def encode(self, prompts, *, max_length=None):
        batch = len(prompts)
        return TextEncoding(torch.zeros(batch, 5, 12), torch.ones(batch, 5, dtype=torch.long),
            self.encoder_id, self.revision, self.context_dim, self.tokenizer_id, self.tokenizer_revision)

def components():
    model = FlowDiT(latent_channels=4, width=32, depth=1, heads=4, patch_size=2, context_dim=12)
    model.checkpoint_sha256 = CHECKPOINT
    model.checkpoint_model_id = "test-flow"
    model.checkpoint_model_version = "1"
    spec = PipelineCompatibilitySpec(
        model_id="test-flow", model_version="1", checkpoint_sha256=CHECKPOINT,
        architecture_id="24k-flow-dit", architecture_revision="1",
        latent_spec=FakeVAE.spec, text_encoder_id="fake-text", text_encoder_revision="r1",
        tokenizer_id="fake-tokenizer", tokenizer_revision="r1",
        context_dim=12, width=32, depth=1, heads=4, patch_size=2,
    )
    return model, FakeVAE(), FakeText(), spec

def test_image_pipeline_requires_full_compatibility_contract():
    model, vae, text, spec = components()
    pipeline = ImageGenerationPipeline(model, vae, text, spec)
    result = pipeline.generate(["a portrait"], height=32, width=32, steps=2, seed=7)
    assert result.images.shape == (1, 3, 32, 32)
    assert result.vae_fingerprint == FakeVAE.spec.fingerprint

def test_rejects_same_channel_count_but_different_vae_identity():
    model, _, text, spec = components()
    class WrongVAE(FakeVAE):
        spec = LatentSpec("other-vae", "r9", 4, 4, 1.0)
    with pytest.raises(ValueError, match="latent-space identity"):
        ImageGenerationPipeline(model, WrongVAE(), text, spec)

def test_rejects_text_encoder_revision_even_when_dimension_matches():
    model, vae, _, spec = components()
    class WrongText(FakeText):
        revision = "different-revision"
    with pytest.raises(ValueError, match="text encoder revision"):
        ImageGenerationPipeline(model, vae, WrongText(), spec)

def test_rejects_tokenizer_revision_mismatch():
    model, vae, _, spec = components()
    class WrongTokenizer(FakeText):
        tokenizer_revision = "other-tokenizer-revision"
    with pytest.raises(ValueError, match="tokenizer revision"):
        ImageGenerationPipeline(model, vae, WrongTokenizer(), spec)

def test_rejects_unverified_or_different_checkpoint():
    model, vae, text, spec = components()
    model.checkpoint_sha256 = "0" * 64
    with pytest.raises(ValueError, match="checkpoint checksum"):
        ImageGenerationPipeline(model, vae, text, spec)

def test_rejects_architecture_revision_mismatch():
    model, vae, text, spec = components()
    model.architecture_revision = "2"
    with pytest.raises(ValueError, match="architecture revision"):
        ImageGenerationPipeline(model, vae, text, spec)

def test_rejects_model_depth_mismatch():
    model, vae, text, spec = components()
    wrong = PipelineCompatibilitySpec(
        model_id=spec.model_id, model_version=spec.model_version,
        checkpoint_sha256=spec.checkpoint_sha256, architecture_id=spec.architecture_id,
        architecture_revision=spec.architecture_revision, latent_spec=spec.latent_spec,
        text_encoder_id=spec.text_encoder_id, text_encoder_revision=spec.text_encoder_revision,
        tokenizer_id=spec.tokenizer_id, tokenizer_revision=spec.tokenizer_revision,
        context_dim=spec.context_dim, width=spec.width, depth=2, heads=spec.heads,
        patch_size=spec.patch_size,
    )
    with pytest.raises(ValueError, match="depth mismatch"):
        ImageGenerationPipeline(model, vae, text, wrong)

def test_runtime_encoding_identity_is_checked_again_after_pipeline_load():
    model, vae, text, spec = components()
    pipeline = ImageGenerationPipeline(model, vae, text, spec)
    class DriftingText(FakeText):
        def encode(self, prompts, *, max_length=None):
            encoded = super().encode(prompts, max_length=max_length)
            return TextEncoding(
                encoded.hidden_states, encoded.attention_mask,
                encoded.encoder_id, "runtime-drift", encoded.context_dim,
                encoded.tokenizer_id, encoded.tokenizer_revision,
            )
    pipeline.text_encoder = DriftingText()
    with pytest.raises(ValueError, match="runtime text encoding identity"):
        pipeline.generate(["portrait"], height=32, width=32, steps=1)

def test_rejects_checkpoint_model_identity_mismatch():
    model, vae, text, spec = components()
    model.checkpoint_model_id = "different-model"
    model.checkpoint_model_version = spec.model_version
    with pytest.raises(ValueError, match="checkpoint identity mismatch"):
        ImageGenerationPipeline(model, vae, text, spec)

def test_rejects_checkpoint_model_version_mismatch():
    model, vae, text, spec = components()
    model.checkpoint_model_id = spec.model_id
    model.checkpoint_model_version = "99"
    with pytest.raises(ValueError, match="checkpoint version mismatch"):
        ImageGenerationPipeline(model, vae, text, spec)
