import pytest

torch = pytest.importorskip("torch")

from core24k.data.latent_cache import LatentMetadata, LatentSample, load_latent_sample, save_latent_sample
from core24k.encoders.contracts import LatentSpec


def test_latent_cache_roundtrip_and_fingerprint_guard(tmp_path):
    spec = LatentSpec("test-vae", "r1", 4, 8, 0.5)
    metadata = LatentMetadata(
        asset_id="asset-1", asset_sha256="a" * 64, caption="portrait",
        source="owned-test-image", license_id="user-owned", rights_verified=True,
        vae_fingerprint=spec.fingerprint, text_encoder_id="test-text",
        text_encoder_revision="r2", context_dim=12,
    )
    sample = LatentSample(
        torch.zeros(1, 4, 8, 8), torch.zeros(1, 5, 12),
        torch.ones(1, 5, dtype=torch.long), metadata,
    )
    path = tmp_path / "sample.pt"
    save_latent_sample(path, sample, spec)
    restored = load_latent_sample(path, spec)
    assert restored.latents.shape == (1, 4, 8, 8)
    incompatible = LatentSpec("other-vae", "r1", 4, 8, 0.5)
    with pytest.raises(ValueError, match="incompatible latent spaces"):
        load_latent_sample(path, incompatible)


def test_latent_cache_rejects_unverified_rights():
    spec = LatentSpec("test-vae", "r1", 4, 8, 0.5)
    metadata = LatentMetadata(
        asset_id="asset-1", asset_sha256="b" * 64, caption="x",
        source="unknown", license_id="", rights_verified=False,
        vae_fingerprint=spec.fingerprint, text_encoder_id="text",
        text_encoder_revision="r1", context_dim=8,
    )
    sample = LatentSample(torch.zeros(1, 4, 8, 8), torch.zeros(1, 2, 8),
                          torch.ones(1, 2), metadata)
    from core24k.data.latent_cache import validate_sample
    with pytest.raises(PermissionError):
        validate_sample(sample, spec)
