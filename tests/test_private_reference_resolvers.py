from io import BytesIO

import pytest
from PIL import Image

from core24k.auth.session import PrincipalContext, TenantScope
from core24k.contracts import GenerationRequest, TaskType
from core24k.profiles.access import ProfilePrincipal, ProfileRecord, ProfileVisibility
from core24k.profiles.store import InMemoryProfileRepository
from core24k.storage.private_assets import (
    AssetKind, AssetStorageError, InMemoryAssetMetadataRepository,
    InMemoryPrivateObjectStore, PrivateAssetService,
)
from core24k.inference.reference_resolvers import PrivateVideoReferenceResolver


def context(subject):
    return PrincipalContext(
        principal=ProfilePrincipal(subject), tenant=TenantScope(subject),
        issuer="issuer", audience="audience", expires_at=2_000_000_000,
    )


def image_bytes():
    stream = BytesIO()
    Image.new("RGB", (24, 24), (20, 40, 60)).save(stream, format="PNG")
    return stream.getvalue()


def setup_assets():
    owner = context("owner")
    profiles = InMemoryProfileRepository()
    profiles.create(ProfileRecord("profile", "owner", ProfileVisibility.PRIVATE), owner)
    objects = InMemoryPrivateObjectStore()
    assets = PrivateAssetService(
        profiles=profiles, objects=objects, metadata=InMemoryAssetMetadataRepository(),
    )
    face = assets.upload(
        profile_id="profile", asset_kind=AssetKind.FACE_REFERENCE,
        content=image_bytes(), context=owner,
    )
    pose = assets.upload(
        profile_id="profile", asset_kind=AssetKind.POSE_REFERENCE,
        content=image_bytes(), context=owner,
    )
    return assets, owner, face, pose


def test_video_resolver_loads_face_and_pose_as_private_rgb_images():
    assets, owner, face, pose = setup_assets()
    resolver = PrivateVideoReferenceResolver(assets, owner)
    request = GenerationRequest(
        TaskType.IMAGE_TO_VIDEO, "animate",
        face_reference_id=face.asset_id, pose_reference_id=pose.asset_id,
        frames=24, fps=24,
    )
    resolved = resolver.resolve_video_inputs(request)
    assert len(resolved["reference_images"]) == 2
    assert all(image.mode == "RGB" and image.size == (24, 24)
               for image in resolved["reference_images"])


def test_video_resolver_rejects_cross_tenant_reference():
    assets, _, face, _ = setup_assets()
    resolver = PrivateVideoReferenceResolver(assets, context("attacker"))
    request = GenerationRequest(
        TaskType.IMAGE_TO_VIDEO, "animate",
        face_reference_id=face.asset_id, frames=24, fps=24,
    )
    with pytest.raises(AssetStorageError):
        resolver.resolve_video_inputs(request)


def test_video_resolver_rejects_reference_role_mismatch():
    assets, owner, _, pose = setup_assets()
    resolver = PrivateVideoReferenceResolver(assets, owner)
    request = GenerationRequest(
        TaskType.IMAGE_TO_VIDEO, "animate",
        face_reference_id=pose.asset_id, frames=24, fps=24,
    )
    with pytest.raises(AssetStorageError, match="kind"):
        resolver.resolve_video_inputs(request)
