from io import BytesIO

import pytest

torch = pytest.importorskip("torch")
Image = pytest.importorskip("PIL.Image")

from core24k.auth.session import PrincipalContext, TenantScope
from core24k.profiles.access import ProfilePrincipal, ProfileRecord, ProfileVisibility
from core24k.profiles.store import InMemoryProfileRepository
from core24k.storage.private_assets import (
    InMemoryAssetMetadataRepository,
    InMemoryPrivateObjectStore,
    PrivateAssetService,
)
from core24k.jobs.private_tensor_assets import PrivateTensorAssetStore


def test_native_tensor_asset_store_round_trips_profile_scoped_rgb_image():
    context = PrincipalContext(
        principal=ProfilePrincipal("owner"),
        tenant=TenantScope("owner"),
        issuer="issuer",
        audience="audience",
        expires_at=2_000_000_000,
    )
    profiles = InMemoryProfileRepository()
    profile = ProfileRecord(
        profile_id="profile-1",
        owner_id="owner",
        visibility=ProfileVisibility.PRIVATE,
        display_name="Kara",
    )
    profiles.create(profile, context)
    service = PrivateAssetService(
        profiles=profiles,
        objects=InMemoryPrivateObjectStore(),
        metadata=InMemoryAssetMetadataRepository(),
    )
    store = PrivateTensorAssetStore(service)
    source = torch.zeros((3, 12, 16), dtype=torch.float32)
    source[0] = 0.75
    asset_id = store.save_image(source, profile_id="profile-1", context=context)
    restored = store.load_image(asset_id, context=context)
    assert restored.shape == (3, 12, 16)
    assert restored.dtype == torch.float32
    assert torch.allclose(restored[0], torch.full((12, 16), 0.749, dtype=torch.float32), atol=0.01)
    assert torch.allclose(restored[1:], torch.zeros((2, 12, 16)), atol=0.01)


def test_native_tensor_asset_store_rejects_missing_auth_context():
    store = PrivateTensorAssetStore(None)  # type: ignore[arg-type]
    with pytest.raises(Exception, match="asset_context_invalid"):
        store.load_image("asset-id", context=None)


def test_native_video_asset_store_encodes_and_persists_mp4():
    pytest.importorskip("imageio_ffmpeg")
    context = PrincipalContext(
        principal=ProfilePrincipal("owner"), tenant=TenantScope("owner"),
        issuer="issuer", audience="audience", expires_at=2_000_000_000,
    )
    profiles = InMemoryProfileRepository()
    profiles.create(ProfileRecord(
        profile_id="video-profile", owner_id="owner",
        visibility=ProfileVisibility.PRIVATE, display_name="Video profile",
    ), context)
    service = PrivateAssetService(
        profiles=profiles, objects=InMemoryPrivateObjectStore(),
        metadata=InMemoryAssetMetadataRepository(),
    )
    store = PrivateTensorAssetStore(service)
    frames = torch.zeros((3, 3, 32, 48), dtype=torch.float32)
    frames[:, 0] = 0.8
    asset_id = store.save_video(frames, fps=6, profile_id="video-profile", context=context)
    record, content = service.read_private_asset(asset_id, context)
    assert record.media_type == "video/mp4"
    assert record.asset_kind.value == "native_video"
    assert content[4:8] == b"ftyp"
    assert len(content) > 100
