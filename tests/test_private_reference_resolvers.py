from io import BytesIO

import pytest
import torch
from PIL import Image

from core24k.auth.session import PrincipalContext, TenantScope
from core24k.contracts import GenerationRequest, TaskType
from core24k.inference.reference_resolvers import (
    PrivateImageVisualReferenceResolver, PrivateVideoReferenceResolver,
)
from core24k.profiles.access import ProfilePrincipal, ProfileRecord, ProfileVisibility
from core24k.profiles.store import InMemoryProfileRepository
from core24k.storage.private_assets import (
    AssetKind, AssetStorageError, InMemoryAssetMetadataRepository,
    InMemoryPrivateObjectStore, PrivateAssetService,
)


def context(subject):
    return PrincipalContext(
        principal=ProfilePrincipal(subject), tenant=TenantScope(subject),
        issuer="issuer", audience="audience", expires_at=2_000_000_000,
    )


def png():
    stream = BytesIO()
    Image.new("RGB", (24, 24), (90, 50, 20)).save(stream, format="PNG")
    return stream.getvalue()


def setup_assets():
    owner = context("owner")
    profiles = InMemoryProfileRepository()
    profiles.create(ProfileRecord("profile", "owner", ProfileVisibility.PRIVATE), owner)
    assets = PrivateAssetService(
        profiles=profiles, objects=InMemoryPrivateObjectStore(),
        metadata=InMemoryAssetMetadataRepository(),
    )
    face = assets.upload(
        profile_id="profile", asset_kind=AssetKind.FACE_REFERENCE,
        content=png(), context=owner,
    )
    pose = assets.upload(
        profile_id="profile", asset_kind=AssetKind.POSE_REFERENCE,
        content=png(), context=owner,
    )
    return assets, owner, face, pose


class IdentityExtractor:
    def extract_identity_features(self, image_bytes):
        assert image_bytes
        return torch.ones((1, 512))


class PoseExtractor:
    def extract_pose_keypoints(self, image_bytes):
        assert image_bytes
        return torch.ones((1, 17, 3)) * 0.5


def test_image_resolver_maps_face_and_pose_to_distinct_tokenizer_inputs():
    assets, owner, face, pose = setup_assets()
    resolver = PrivateImageVisualReferenceResolver(
        assets, owner, identity_extractor=IdentityExtractor(),
        pose_extractor=PoseExtractor(),
    )
    request = GenerationRequest(
        TaskType.TEXT_TO_IMAGE, "portrait",
        face_reference_id=face.asset_id, pose_reference_id=pose.asset_id,
    )
    resolved = resolver.resolve_visual_inputs(request)["visual_inputs"]
    assert tuple(resolved["identity"].shape) == (1, 512)
    assert tuple(resolved["pose"].shape) == (1, 17, 3)


def test_image_resolver_fails_closed_when_feature_extractor_missing():
    assets, owner, face, _ = setup_assets()
    resolver = PrivateImageVisualReferenceResolver(assets, owner)
    request = GenerationRequest(
        TaskType.TEXT_TO_IMAGE, "portrait", face_reference_id=face.asset_id,
    )
    with pytest.raises(RuntimeError, match="identity feature extractor"):
        resolver.resolve_visual_inputs(request)


def test_image_resolver_rejects_cross_tenant_reference():
    assets, _, face, _ = setup_assets()
    resolver = PrivateImageVisualReferenceResolver(
        assets, context("attacker"), identity_extractor=IdentityExtractor(),
    )
    request = GenerationRequest(
        TaskType.TEXT_TO_IMAGE, "portrait", face_reference_id=face.asset_id,
    )
    with pytest.raises(AssetStorageError):
        resolver.resolve_visual_inputs(request)


def test_image_resolver_rejects_generic_ids_and_invalid_extractor_shapes():
    assets, owner, face, _ = setup_assets()

    class BadExtractor:
        def extract_identity_features(self, image_bytes):
            return torch.ones((512,))

    resolver = PrivateImageVisualReferenceResolver(
        assets, owner, identity_extractor=BadExtractor(),
    )
    generic = GenerationRequest(
        TaskType.TEXT_TO_IMAGE, "portrait", reference_ids=("asset_ref123",),
    )
    with pytest.raises(ValueError, match="generic reference_ids"):
        resolver.resolve_visual_inputs(generic)
    wrong_shape = GenerationRequest(
        TaskType.TEXT_TO_IMAGE, "portrait", face_reference_id=face.asset_id,
    )
    with pytest.raises(ValueError, match="identity features"):
        resolver.resolve_visual_inputs(wrong_shape)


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


def test_private_edit_resolver_loads_source_and_explicit_binary_mask():
    assets, owner, _, _ = setup_assets()
    source = assets.upload(
        profile_id="profile", asset_kind=AssetKind.BODY_REFERENCE,
        content=png(), context=owner,
    )
    mask_stream = BytesIO()
    mask_image = Image.new("L", (24, 24), 0)
    for x in range(12):
        for y in range(24):
            mask_image.putpixel((x, y), 255)
    mask_image.save(mask_stream, format="PNG")
    mask = assets.upload(
        profile_id="profile", asset_kind=AssetKind.OTHER,
        content=mask_stream.getvalue(), context=owner,
    )
    from core24k.inference.reference_resolvers import PrivateImageEditReferenceResolver
    resolver = PrivateImageEditReferenceResolver(assets, owner)
    request = GenerationRequest(
        TaskType.IMAGE_EDIT, "change the editable area",
        reference_ids=(source.asset_id, mask.asset_id), width=24, height=24,
    )
    resolved = resolver.resolve_edit_inputs(request)
    assert tuple(resolved["source_images"].shape) == (1, 3, 24, 24)
    assert tuple(resolved["edit_mask"].shape) == (1, 1, 24, 24)
    assert torch.all(resolved["edit_mask"][..., :, :12] == 1)
    assert torch.all(resolved["edit_mask"][..., :, 12:] == 0)


def test_private_edit_resolver_rejects_missing_mask_and_cross_tenant_assets():
    assets, owner, _, _ = setup_assets()
    source = assets.upload(
        profile_id="profile", asset_kind=AssetKind.BODY_REFERENCE,
        content=png(), context=owner,
    )
    from core24k.inference.reference_resolvers import PrivateImageEditReferenceResolver
    resolver = PrivateImageEditReferenceResolver(assets, owner)
    missing_mask = GenerationRequest(
        TaskType.IMAGE_EDIT, "edit", reference_ids=(source.asset_id,),
    )
    with pytest.raises(ValueError, match="exactly two"):
        resolver.resolve_edit_inputs(missing_mask)
    attacker = PrivateImageEditReferenceResolver(assets, context("attacker"))
    with pytest.raises(AssetStorageError):
        attacker.resolve_edit_inputs(GenerationRequest(
            TaskType.IMAGE_EDIT, "edit",
            reference_ids=(source.asset_id, source.asset_id),
        ))



def test_recovery_resolver_accepts_durable_private_asset_id_mapping():
    assets, owner, face, pose = setup_assets()
    resolver = PrivateImageVisualReferenceResolver(
        assets, owner, identity_extractor=IdentityExtractor(),
        pose_extractor=PoseExtractor(),
    )
    resolved = resolver.resolve_asset_references({
        "face_reference_id": face.asset_id,
        "pose_reference_id": pose.asset_id,
    })["visual_inputs"]
    assert tuple(resolved["identity"].shape) == (1, 512)
    assert tuple(resolved["pose"].shape) == (1, 17, 3)


def test_recovery_resolver_rejects_unknown_visual_reference_role():
    assets, owner, face, _ = setup_assets()
    resolver = PrivateImageVisualReferenceResolver(
        assets, owner, identity_extractor=IdentityExtractor(),
    )
    with pytest.raises(ValueError, match="only face_reference_id"):
        resolver.resolve_asset_references({"untrusted_path": face.asset_id})
