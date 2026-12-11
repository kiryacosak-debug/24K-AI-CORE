import pytest

torch = pytest.importorskip("torch")

from core24k.encoders.contracts import LatentSpec, TextEncoding
from core24k.models.flow_dit import FlowDiT
from core24k.pipeline.image import ImageGenerationPipeline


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
    context_dim = 12
    def encode(self, prompts, *, max_length=None):
        batch = len(prompts)
        return TextEncoding(
            torch.zeros(batch, 5, 12), torch.ones(batch, 5, dtype=torch.long),
            self.encoder_id, self.revision, self.context_dim,
        )


def test_image_pipeline_composes_loaded_components():
    model = FlowDiT(latent_channels=4, width=32, depth=1, heads=4,
                    patch_size=2, context_dim=12)
    pipeline = ImageGenerationPipeline(model, FakeVAE(), FakeText())
    result = pipeline.generate(["a portrait"], height=32, width=32, steps=2, seed=7)
    assert result.images.shape == (1, 3, 32, 32)
    assert result.latents.shape == (1, 4, 8, 8)
    assert result.vae_fingerprint == FakeVAE.spec.fingerprint


def test_image_pipeline_rejects_incompatible_dimensions():
    model = FlowDiT(latent_channels=4, width=32, depth=1, heads=4,
                    patch_size=2, context_dim=12)
    pipeline = ImageGenerationPipeline(model, FakeVAE(), FakeText())
    with pytest.raises(ValueError, match="multiples"):
        pipeline.generate(["portrait"], height=30, width=32, steps=1)


def test_image_pipeline_passes_visual_condition_tokens():
    model = FlowDiT(latent_channels=4, width=32, depth=1, heads=4,
                    patch_size=2, context_dim=12,
                    visual_context_dims={"identity": 8, "pose": 6})
    pipeline = ImageGenerationPipeline(model, FakeVAE(), FakeText())
    result = pipeline.generate(
        ["portrait"], height=32, width=32, steps=2, seed=7,
        visual_contexts={"identity": torch.randn(1, 2, 8),
                         "pose": torch.randn(1, 5, 6)},
        visual_masks={"pose": torch.ones(1, 5, dtype=torch.bool)},
    )
    assert result.images.shape == (1, 3, 32, 32)


def test_image_pipeline_rejects_unconfigured_visual_branch():
    model = FlowDiT(latent_channels=4, width=32, depth=1, heads=4,
                    patch_size=2, context_dim=12)
    pipeline = ImageGenerationPipeline(model, FakeVAE(), FakeText())
    with pytest.raises(ValueError, match="unconfigured"):
        pipeline.generate(["portrait"], height=32, width=32, steps=1,
                          visual_contexts={"identity": torch.randn(1, 2, 12)})


def test_image_pipeline_tokenizes_raw_visual_inputs():
    model = FlowDiT(latent_channels=4, width=32, depth=1, heads=4,
                    patch_size=2, context_dim=12,
                    visual_context_dims={"identity": 8, "pose": 6, "depth": 4, "edit": 4},
                    visual_input_dims={"identity": 16, "pose": 3, "depth": 1, "edit": 1},
                    visual_spatial_patch_size=4)
    pipeline = ImageGenerationPipeline(model, FakeVAE(), FakeText())
    result = pipeline.generate(
        ["portrait"], height=32, width=32, steps=2, seed=7,
        visual_inputs={
            "identity": torch.randn(1, 16),
            "pose": torch.tensor([[[.5, .2, .9], [.3, .7, .8]]]),
            "depth": torch.rand(1, 1, 16, 16),
            "edit": torch.rand(1, 1, 16, 16),
        },
    )
    assert result.images.shape == (1, 3, 32, 32)


def test_image_pipeline_preserves_pixels_outside_edit_mask_exactly():
    model = FlowDiT(latent_channels=4, width=32, depth=1, heads=4,
                    patch_size=2, context_dim=12)
    pipeline = ImageGenerationPipeline(model, FakeVAE(), FakeText())
    source = torch.rand(1, 3, 32, 32) * 2 - 1
    mask = torch.zeros(1, 1, 32, 32)
    mask[:, :, 8:24, 8:24] = 1
    result = pipeline.generate(
        ["replace the central object"], height=32, width=32, steps=2, seed=3,
        source_images=source, edit_mask=mask,
    )
    protected = mask == 0
    assert torch.equal(result.images.masked_select(protected.expand_as(source)),
                       source.masked_select(protected.expand_as(source)))
