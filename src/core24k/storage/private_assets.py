"""Private reference-image storage with tenant authorization and fail-closed validation.

This module defines provider-neutral contracts and in-memory test adapters.
A production object-store adapter must use a private bucket/container and
short-lived signed URLs; never expose object keys as public URLs.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
from threading import RLock
from typing import Protocol
from uuid import uuid4

from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.profiles.access import ProfileAccessError, can_update_profile
from core24k.profiles.store import ProfileRepository
from core24k.storage.image_validation import ImageSanitizer, ImageValidationError
from core24k.storage.image_validation import ImageSanitizer, ImageValidationError


class AssetStorageError(PermissionError):
    """Raised when an asset is invalid, missing, or outside the caller's tenant."""


class AssetKind(str, Enum):
    FACE_REFERENCE = "face_reference"
    POSE_REFERENCE = "pose_reference"
    BODY_REFERENCE = "body_reference"
    OTHER = "other"


@dataclass(frozen=True)
class AssetMetadata:
    asset_id: str
    tenant_id: str
    owner_subject: str
    profile_id: str
    object_key: str
    asset_kind: AssetKind
    content_sha256: str
    media_type: str
    byte_size: int


class PrivateObjectStore(Protocol):
    def put_private(self, object_key: str, content: bytes, media_type: str) -> None: ...
    def delete(self, object_key: str) -> None: ...
    def presign_get(self, object_key: str, expires_in_seconds: int) -> str: ...


class AssetMetadataRepository(Protocol):
    def create(self, metadata: AssetMetadata, context: PrincipalContext) -> None: ...
    def get(self, asset_id: str, context: PrincipalContext) -> AssetMetadata: ...
    def delete(self, asset_id: str, context: PrincipalContext) -> AssetMetadata: ...


class InMemoryPrivateObjectStore:
    """Test adapter only; data disappears with the process and is not encrypted."""

    def __init__(self) -> None:
        self.objects: dict[str, tuple[bytes, str]] = {}
        self._lock = RLock()

    def put_private(self, object_key: str, content: bytes, media_type: str) -> None:
        with self._lock:
            if object_key in self.objects:
                raise AssetStorageError("object key collision")
            self.objects[object_key] = (bytes(content), media_type)

    def delete(self, object_key: str) -> None:
        with self._lock:
            self.objects.pop(object_key, None)

    def presign_get(self, object_key: str, expires_in_seconds: int) -> str:
        with self._lock:
            if object_key not in self.objects:
                raise KeyError(object_key)
        # A fake URL makes this adapter unsuitable for real downloads.
        return f"memory://private/{object_key}?expires_in={expires_in_seconds}"


class InMemoryAssetMetadataRepository:
    """Tenant-isolated test adapter; not durable production persistence."""

    def __init__(self) -> None:
        self._records: dict[str, AssetMetadata] = {}
        self._lock = RLock()

    def create(self, metadata: AssetMetadata, context: PrincipalContext) -> None:
        require_same_tenant(metadata.tenant_id, context)
        if metadata.owner_subject != context.principal.user_id:
            raise AssetStorageError("asset owner does not match authenticated account")
        with self._lock:
            if metadata.asset_id in self._records:
                raise ValueError("asset_id already exists")
            self._records[metadata.asset_id] = metadata

    def get(self, asset_id: str, context: PrincipalContext) -> AssetMetadata:
        with self._lock:
            metadata = self._records.get(asset_id)
            if metadata is None:
                raise KeyError(asset_id)
            try:
                require_same_tenant(metadata.tenant_id, context)
            except PermissionError as exc:
                raise AssetStorageError("asset is private or unavailable") from exc
            return metadata

    def delete(self, asset_id: str, context: PrincipalContext) -> AssetMetadata:
        metadata = self.get(asset_id, context)
        with self._lock:
            del self._records[asset_id]
        return metadata


class PrivateAssetService:
    """Authorizes profile ownership, validates bytes, and stores private assets."""

    MAX_BYTES = 20 * 1024 * 1024
    MAX_SIGNED_URL_SECONDS = 300
    _SIGNATURES = (
        (b"\x89PNG\r
\x1a
", "image/png"),
        (b"\xff\xd8\xff", "image/jpeg"),
    )

    def __init__(
        self,
        *,
        profiles: ProfileRepository,
        objects: PrivateObjectStore,
        metadata: AssetMetadataRepository,
        image_sanitizer: ImageSanitizer | None = None,
    ) -> None:
        self._profiles = profiles
        self._objects = objects
        self._metadata = metadata
        self._image_sanitizer = image_sanitizer or ImageSanitizer(max_bytes=self.MAX_BYTES)
        self._image_sanitizer = image_sanitizer or ImageSanitizer(max_bytes=self.MAX_BYTES)

    @classmethod
    def _detect_media_type(cls, content: bytes) -> str:
        if any(content.startswith(signature) for signature, _ in cls._SIGNATURES):
            return next(media for signature, media in cls._SIGNATURES if content.startswith(signature))
        if (
            len(content) >= 12
            and content[:4] == b"RIFF"
            and content[8:12] == b"WEBP"
        ):
            return "image/webp"
        raise AssetStorageError("unsupported image format; use PNG, JPEG, or WebP")

    @classmethod
    def _validate_content(cls, content: bytes) -> str:
        if not isinstance(content, bytes) or not content:
            raise AssetStorageError("image content must be non-empty bytes")
        if len(content) > cls.MAX_BYTES:
            raise AssetStorageError("image exceeds the 20 MiB upload limit")
        return cls._detect_media_type(content)

    def upload(
        self,
        *,
        profile_id: str,
        asset_kind: AssetKind,
        content: bytes,
        context: PrincipalContext,
    ) -> AssetMetadata:
        try:
            sanitized = self._image_sanitizer.sanitize(content)
        except ImageValidationError as exc:
            raise AssetStorageError(str(exc)) from exc
        content = sanitized.content
        media_type = sanitized.media_type
        profile = self._profiles.get(profile_id, context)
        if not can_update_profile(profile, context.principal):
            raise ProfileAccessError("only the profile owner may add reference assets")

        tenant_id = context.tenant.tenant_id
        tenant_namespace = sha256(tenant_id.encode("utf-8")).hexdigest()[:24]
        asset_id = str(uuid4())
        object_key = f"private/{tenant_namespace}/assets/{asset_id}"
        record = AssetMetadata(
            asset_id=asset_id,
            tenant_id=tenant_id,
            owner_subject=context.principal.user_id,
            profile_id=profile_id,
            object_key=object_key,
            asset_kind=asset_kind,
            content_sha256=sha256(content).hexdigest(),
            media_type=media_type,
            byte_size=len(content),
        )

        self._objects.put_private(object_key, content, media_type)
        try:
            self._metadata.create(record, context)
        except Exception:
            # Compensate for an object written without a metadata row.
            self._objects.delete(object_key)
            raise
        return record

    def signed_download_url(
        self,
        asset_id: str,
        context: PrincipalContext,
        *,
        expires_in_seconds: int = 120,
    ) -> str:
        if not 1 <= expires_in_seconds <= self.MAX_SIGNED_URL_SECONDS:
            raise ValueError("signed URL lifetime must be between 1 and 300 seconds")
        record = self._metadata.get(asset_id, context)
        require_same_tenant(record.tenant_id, context)
        return self._objects.presign_get(record.object_key, expires_in_seconds)

    def delete(self, asset_id: str, context: PrincipalContext) -> None:
        record = self._metadata.get(asset_id, context)
        require_same_tenant(record.tenant_id, context)
        self._objects.delete(record.object_key)
        self._metadata.delete(asset_id, context)
