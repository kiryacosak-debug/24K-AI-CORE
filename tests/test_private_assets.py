from dataclasses import replace

import pytest

from core24k.auth.session import PrincipalContext, TenantScope
from core24k.profiles.access import ProfilePrincipal, ProfileRecord, ProfileVisibility
from core24k.profiles.store import InMemoryProfileRepository
from core24k.storage.private_assets import (
    AssetKind,
    AssetStorageError,
    InMemoryAssetMetadataRepository,
    InMemoryPrivateObjectStore,
    PrivateAssetService,
)


PNG = b"\x89PNG\r\n\x1a\n" + b"test-image-payload"


def context(subject: str) -> PrincipalContext:
    return PrincipalContext(
        principal=ProfilePrincipal(subject),
        tenant=TenantScope(subject),
        issuer="issuer",
        audience="audience",
        expires_at=2_000_000_000,
    )


def service():
    profiles = InMemoryProfileRepository()
    objects = InMemoryPrivateObjectStore()
    metadata = InMemoryAssetMetadataRepository()
    return PrivateAssetService(profiles=profiles, objects=objects, metadata=metadata), profiles, objects, metadata


def test_upload_stores_private_object_and_sha256_metadata():
    svc, profiles, objects, metadata = service()
    owner = context("owner")
    profiles.create(ProfileRecord("kara-user-profile", "owner", ProfileVisibility.PRIVATE), owner)
    record = svc.upload(
        profile_id="kara-user-profile",
        asset_kind=AssetKind.FACE_REFERENCE,
        content=PNG,
        context=owner,
    )
    assert record.media_type == "image/png"
    assert record.byte_size == len(PNG)
    assert len(record.content_sha256) == 64
    assert record.object_key.startswith("private/")
    stored_bytes = objects.objects[record.object_key][0]\n    assert stored_bytes != PNG  # decoded and re-encoded; metadata is not copied\n    with Image.open(BytesIO(stored_bytes)) as stored:\n        assert stored.size == (32, 24)\n        assert stored.getexif() == {}
    assert metadata.get(record.asset_id, owner) == record


def test_cross_tenant_download_is_denied():
    svc, profiles, _, _ = service()
    owner = context("owner")
    profiles.create(ProfileRecord("profile", "owner", ProfileVisibility.PRIVATE), owner)
    record = svc.upload(profile_id="profile", asset_kind=AssetKind.OTHER, content=PNG, context=owner)
    with pytest.raises(AssetStorageError):
        svc.signed_download_url(record.asset_id, context("attacker"))


def test_public_profile_does_not_make_reference_assets_public():
    svc, profiles, _, _ = service()
    owner = context("owner")
    visitor = context("visitor")
    profiles.create(ProfileRecord("public-profile", "owner", ProfileVisibility.PUBLIC), owner)
    with pytest.raises(PermissionError):
        svc.upload(
            profile_id="public-profile",
            asset_kind=AssetKind.FACE_REFERENCE,
            content=PNG,
            context=visitor,
        )


def test_only_owner_can_upload_reference_to_profile():
    svc, profiles, _, _ = service()
    owner = context("owner")
    stranger = context("stranger")
    profiles.create(ProfileRecord("private-profile", "owner", ProfileVisibility.PRIVATE), owner)
    with pytest.raises(PermissionError):
        svc.upload(
            profile_id="private-profile",
            asset_kind=AssetKind.FACE_REFERENCE,
            content=PNG,
            context=stranger,
        )


def test_rejects_svg_html_and_unknown_content():
    svc, profiles, _, _ = service()
    owner = context("owner")
    profiles.create(ProfileRecord("profile", "owner", ProfileVisibility.PRIVATE), owner)
    for payload in (b"<svg></svg>", b"<html>not an image</html>", b"random", b"\\x89PNG\\r\\n\\x1a\\ntruncated"):
        with pytest.raises(AssetStorageError):
            svc.upload(profile_id="profile", asset_kind=AssetKind.OTHER, content=payload, context=owner)


def test_rejects_empty_and_oversized_content():
    svc, profiles, _, _ = service()
    owner = context("owner")
    profiles.create(ProfileRecord("profile", "owner", ProfileVisibility.PRIVATE), owner)
    with pytest.raises(AssetStorageError):
        svc.upload(profile_id="profile", asset_kind=AssetKind.OTHER, content=b"", context=owner)
    with pytest.raises(AssetStorageError):
        svc.upload(
            profile_id="profile",
            asset_kind=AssetKind.OTHER,
            content=b"x" * (svc.MAX_BYTES + 1),
            context=owner,
        )


def test_signed_url_lifetime_is_bounded():
    svc, profiles, _, _ = service()
    owner = context("owner")
    profiles.create(ProfileRecord("profile", "owner", ProfileVisibility.PRIVATE), owner)
    record = svc.upload(profile_id="profile", asset_kind=AssetKind.OTHER, content=PNG, context=owner)
    with pytest.raises(ValueError):
        svc.signed_download_url(record.asset_id, owner, expires_in_seconds=301)
    url = svc.signed_download_url(record.asset_id, owner, expires_in_seconds=60)
    assert "expires_in=60" in url


def test_delete_removes_object_and_metadata():
    svc, profiles, objects, metadata = service()
    owner = context("owner")
    profiles.create(ProfileRecord("profile", "owner", ProfileVisibility.PRIVATE), owner)
    record = svc.upload(profile_id="profile", asset_kind=AssetKind.OTHER, content=PNG, context=owner)
    svc.delete(record.asset_id, owner)
    assert record.object_key not in objects.objects
    with pytest.raises(KeyError):
        metadata.get(record.asset_id, owner)


def test_upload_compensates_if_metadata_write_fails():
    class BrokenMetadata:
        def create(self, metadata, context):
            raise RuntimeError("database unavailable")

        def get(self, asset_id, context):
            raise KeyError(asset_id)

        def delete(self, asset_id, context):
            raise KeyError(asset_id)

    profiles = InMemoryProfileRepository()
    objects = InMemoryPrivateObjectStore()
    owner = context("owner")
    profiles.create(ProfileRecord("profile", "owner", ProfileVisibility.PRIVATE), owner)
    svc = PrivateAssetService(profiles=profiles, objects=objects, metadata=BrokenMetadata())
    with pytest.raises(RuntimeError):
        svc.upload(profile_id="profile", asset_kind=AssetKind.OTHER, content=PNG, context=owner)
    assert objects.objects == {}
