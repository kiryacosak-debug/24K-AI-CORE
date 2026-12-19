"""Private reference-image storage with tenant authorization and fail-closed validation."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
from threading import RLock
from typing import Protocol
from uuid import uuid4

from core24k.audit.events import AuditEventDraft, AuditRepository
from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.profiles.access import ProfileAccessError, can_update_profile
from core24k.profiles.store import ProfileRepository
from core24k.storage.image_validation import ImageSanitizer, ImageValidationError


class AssetStorageError(PermissionError):
    """Raised when an asset is invalid, missing, or outside the caller's tenant."""


class AssetKind(str, Enum):
    FACE_REFERENCE = "face_reference"
    POSE_REFERENCE = "pose_reference"
    BODY_REFERENCE = "body_reference"
    OTHER = "other"
    NATIVE_IMAGE = "native_image"
    NATIVE_VIDEO = "native_video"
    AUDIO_INPUT = "audio_input"
    POSE_SEQUENCE = "pose_sequence"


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
    def get_private(self, object_key: str) -> bytes: ...
    def delete(self, object_key: str) -> None: ...
    def presign_get(self, object_key: str, expires_in_seconds: int) -> str: ...


class AssetMetadataRepository(Protocol):
    def create(self, metadata: AssetMetadata, context: PrincipalContext) -> None: ...
    def get(self, asset_id: str, context: PrincipalContext) -> AssetMetadata: ...
    def delete(self, asset_id: str, context: PrincipalContext) -> AssetMetadata: ...
    def list_for(self, context: PrincipalContext, *, limit: int) -> tuple[AssetMetadata, ...]: ...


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

    def get_private(self, object_key: str) -> bytes:
        with self._lock:
            stored = self.objects.get(object_key)
            if stored is None:
                raise KeyError(object_key)
            return bytes(stored[0])

    def delete(self, object_key: str) -> None:
        with self._lock:
            self.objects.pop(object_key, None)

    def presign_get(self, object_key: str, expires_in_seconds: int) -> str:
        with self._lock:
            if object_key not in self.objects:
                raise KeyError(object_key)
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
            if metadata.owner_subject != context.principal.user_id:
                raise AssetStorageError("asset is private or unavailable")
            return metadata

    def delete(self, asset_id: str, context: PrincipalContext) -> AssetMetadata:
        metadata = self.get(asset_id, context)
        with self._lock:
            del self._records[asset_id]
        return metadata

    def list_for(self, context: PrincipalContext, *, limit: int) -> tuple[AssetMetadata, ...]:
        require_same_tenant(context.tenant.tenant_id, context)
        with self._lock:
            rows = [r for r in self._records.values() if r.tenant_id == context.tenant.tenant_id and r.owner_subject == context.principal.user_id]
        rows.sort(key=lambda r: r.asset_id, reverse=True)
        return tuple(rows[:limit])


class PrivateAssetService:
    """Authorizes, sanitizes, stores and audits private reference assets."""

    MAX_BYTES = 20 * 1024 * 1024
    MAX_SIGNED_URL_SECONDS = 300

    def __init__(
        self,
        *,
        profiles: ProfileRepository,
        objects: PrivateObjectStore,
        metadata: AssetMetadataRepository,
        image_sanitizer: ImageSanitizer | None = None,
        audit_repository: AuditRepository | None = None,
    ) -> None:
        self._profiles = profiles
        self._objects = objects
        self._metadata = metadata
        self._image_sanitizer = image_sanitizer or ImageSanitizer(max_bytes=self.MAX_BYTES)
        self._audit = audit_repository

    def upload(
        self,
        *,
        profile_id: str,
        asset_kind: AssetKind,
        content: bytes,
        context: PrincipalContext,
    ) -> AssetMetadata:
        if asset_kind not in {
            AssetKind.FACE_REFERENCE, AssetKind.POSE_REFERENCE,
            AssetKind.BODY_REFERENCE, AssetKind.OTHER,
        }:
            raise AssetStorageError("use the dedicated upload route for non-image media")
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
        metadata_created = False
        try:
            self._metadata.create(record, context)
            metadata_created = True
            if self._audit is not None:
                self._audit.append(
                    AuditEventDraft(
                        tenant_id=tenant_id,
                        actor_subject=context.principal.user_id,
                        action="asset.uploaded",
                        resource_type="profile_assets",
                        resource_id=profile_id,
                        metadata={
                            "asset_id": asset_id,
                            "content_sha256": record.content_sha256,
                            "media_type": media_type,
                            "byte_size": record.byte_size,
                            "asset_kind": asset_kind.value,
                        },
                    ),
                    context,
                )
        except Exception:
            if metadata_created:
                try:
                    self._metadata.delete(asset_id, context)
                except Exception:
                    pass
            self._objects.delete(object_key)
            raise
        return record


    def upload_audio_input(
        self, *, profile_id: str, content: bytes, rights_verified: bool,
        rights_provenance: str, context: PrincipalContext,
    ) -> AssetMetadata:
        """Persist a caller-attested PCM WAV as a private profile-owned input asset."""
        if rights_verified is not True or not isinstance(rights_provenance, str) or not rights_provenance.strip():
            raise PermissionError("audio ingestion requires explicit rights confirmation and provenance")
        if not isinstance(content, bytes) or not content or len(content) > 32 * 1024 * 1024:
            raise AssetStorageError("audio input is empty or exceeds the byte limit")
        if len(content) < 44 or content[:4] != b"RIFF" or content[8:12] != b"WAVE":
            raise AssetStorageError("audio input must be a PCM WAV container")
        profile = self._profiles.get(profile_id, context)
        if not can_update_profile(profile, context.principal):
            raise ProfileAccessError("only the profile owner may add audio inputs")
        tenant_id = context.tenant.tenant_id
        namespace = sha256(tenant_id.encode("utf-8")).hexdigest()[:24]
        asset_id = str(uuid4())
        object_key = f"private/{namespace}/assets/{asset_id}"
        record = AssetMetadata(
            asset_id=asset_id, tenant_id=tenant_id,
            owner_subject=context.principal.user_id, profile_id=profile_id,
            object_key=object_key, asset_kind=AssetKind.AUDIO_INPUT,
            content_sha256=sha256(content).hexdigest(),
            media_type="audio/wav", byte_size=len(content),
        )
        self._objects.put_private(object_key, content, "audio/wav")
        created = False
        try:
            self._metadata.create(record, context)
            created = True
            if self._audit is not None:
                self._audit.append(AuditEventDraft(
                    tenant_id=tenant_id, actor_subject=context.principal.user_id,
                    action="asset.audio_ingested", resource_type="profile_assets",
                    resource_id=profile_id,
                    metadata={
                        "asset_id": asset_id, "content_sha256": record.content_sha256,
                        "media_type": record.media_type, "byte_size": record.byte_size,
                        "asset_kind": record.asset_kind.value,
                        "rights_verified": True,
                        "rights_provenance": rights_provenance.strip()[:1000],
                    },
                ), context)
        except Exception:
            if created:
                try:
                    self._metadata.delete(asset_id, context)
                except Exception:
                    pass
            self._objects.delete(object_key)
            raise
        return record

    def upload_pose_sequence(
        self, *, profile_id: str, content: bytes,
        rights_verified: bool, rights_provenance: str,
        context: PrincipalContext,
    ) -> AssetMetadata:
        """Store an explicitly rights-attested MP4 as a private pose-sequence input."""
        if self._audit is None:
            raise RuntimeError("pose-sequence rights attestation requires a durable audit repository")
        if rights_verified is not True:
            raise PermissionError("pose-sequence ingestion requires explicit rights confirmation")
        if (
            not isinstance(rights_provenance, str)
            or not rights_provenance.strip()
            or len(rights_provenance.strip()) > 1000
        ):
            raise ValueError("pose-sequence rights provenance is required")
        if (
            not isinstance(content, bytes) or len(content) < 12
            or len(content) > 32 * 1024 * 1024
            or content[4:8] != b"ftyp"
        ):
            raise AssetStorageError("pose-sequence input must be a valid bounded MP4 container")
        profile = self._profiles.get(profile_id, context)
        if not can_update_profile(profile, context.principal):
            raise ProfileAccessError("only the profile owner may add pose-sequence assets")
        tenant_id = context.tenant.tenant_id
        namespace = sha256(tenant_id.encode("utf-8")).hexdigest()[:24]
        asset_id = str(uuid4())
        object_key = f"private/{namespace}/assets/{asset_id}"
        record = AssetMetadata(
            asset_id=asset_id, tenant_id=tenant_id,
            owner_subject=context.principal.user_id, profile_id=profile_id,
            object_key=object_key, asset_kind=AssetKind.POSE_SEQUENCE,
            content_sha256=sha256(content).hexdigest(),
            media_type="video/mp4", byte_size=len(content),
        )
        self._objects.put_private(object_key, content, record.media_type)
        created = False
        try:
            self._metadata.create(record, context)
            created = True
            if self._audit is not None:
                self._audit.append(
                    AuditEventDraft(
                        tenant_id=tenant_id,
                        actor_subject=context.principal.user_id,
                        action="asset.pose_sequence_uploaded",
                        resource_type="profile_assets",
                        resource_id=profile_id,
                        metadata={
                            "asset_id": asset_id,
                            "content_sha256": record.content_sha256,
                            "media_type": record.media_type,
                            "byte_size": record.byte_size,
                            "rights_verified": True,
                            "rights_provenance": rights_provenance.strip()[:1000],
                        },
                    ),
                    context,
                )
        except Exception:
            if created:
                try:
                    self._metadata.delete(asset_id, context)
                except Exception:
                    pass
            self._objects.delete(object_key)
            raise
        return record

    def upload_generated_media(
        self, *, profile_id: str, asset_kind: AssetKind, content: bytes,
        media_type: str, context: PrincipalContext,
    ) -> AssetMetadata:
        """Persist a native PNG or MP4 output inside an authorized private profile."""
        allowed = {AssetKind.NATIVE_IMAGE: "image/png", AssetKind.NATIVE_VIDEO: "video/mp4"}
        if allowed.get(asset_kind) != media_type:
            raise AssetStorageError("generated media type does not match asset kind")
        if not isinstance(content, bytes) or not content or len(content) > 250 * 1024 * 1024:
            raise AssetStorageError("generated media is empty or too large")
        if media_type == "image/png":
            try:
                content = self._image_sanitizer.sanitize(content).content
            except ImageValidationError as exc:
                raise AssetStorageError(str(exc)) from exc
        elif len(content) < 12 or content[4:8] != b"ftyp":
            raise AssetStorageError("generated MP4 container signature is invalid")
        profile = self._profiles.get(profile_id, context)
        if not can_update_profile(profile, context.principal):
            raise ProfileAccessError("only the profile owner may add generated assets")
        tenant_id = context.tenant.tenant_id
        namespace = sha256(tenant_id.encode("utf-8")).hexdigest()[:24]
        asset_id = str(uuid4())
        object_key = f"private/{namespace}/assets/{asset_id}"
        record = AssetMetadata(
            asset_id=asset_id, tenant_id=tenant_id,
            owner_subject=context.principal.user_id, profile_id=profile_id,
            object_key=object_key, asset_kind=asset_kind,
            content_sha256=sha256(content).hexdigest(),
            media_type=media_type, byte_size=len(content),
        )
        self._objects.put_private(object_key, content, media_type)
        created = False
        try:
            self._metadata.create(record, context)
            created = True
            if self._audit is not None:
                self._audit.append(AuditEventDraft(
                    tenant_id=tenant_id, actor_subject=context.principal.user_id,
                    action="asset.generated", resource_type="profile_assets",
                    resource_id=profile_id,
                    metadata={"asset_id": asset_id, "content_sha256": record.content_sha256,
                              "media_type": media_type, "byte_size": record.byte_size,
                              "asset_kind": asset_kind.value},
                ), context)
        except Exception:
            if created:
                try:
                    self._metadata.delete(asset_id, context)
                except Exception:
                    pass
            self._objects.delete(object_key)
            raise
        return record

    def list_assets(self, context: PrincipalContext, *, limit: int = 50) -> tuple[AssetMetadata, ...]:
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("asset list limit must be between 1 and 100")
        require_same_tenant(context.tenant.tenant_id, context)
        return self._metadata.list_for(context, limit=limit)

    def get_private_asset_metadata(
        self,
        asset_id: str,
        context: PrincipalContext,
        *,
        expected_kind: AssetKind | None = None,
    ) -> AssetMetadata:
        """Return tenant/owner/kind-checked metadata without downloading object bytes."""
        record = self._metadata.get(asset_id, context)
        require_same_tenant(record.tenant_id, context)
        if record.owner_subject != context.principal.user_id:
            raise AssetStorageError("asset is private or unavailable")
        if expected_kind is not None and record.asset_kind is not expected_kind:
            raise AssetStorageError("reference asset kind does not match requested role")
        return record

    def read_private_asset(
        self,
        asset_id: str,
        context: PrincipalContext,
        *,
        expected_kind: AssetKind | None = None,
    ) -> tuple[AssetMetadata, bytes]:
        """Return verified private bytes only after tenant, owner and kind checks."""
        record = self.get_private_asset_metadata(
            asset_id, context, expected_kind=expected_kind,
        )
        try:
            content = self._objects.get_private(record.object_key)
        except Exception as exc:
            raise AssetStorageError("private reference bytes are unavailable") from exc
        if not isinstance(content, bytes) or len(content) != record.byte_size:
            raise AssetStorageError("private reference bytes failed integrity validation")
        if sha256(content).hexdigest() != record.content_sha256:
            raise AssetStorageError("private reference checksum mismatch")
        if record.media_type == "image/png":
            try:
                self._image_sanitizer.sanitize(content)
            except ImageValidationError as exc:
                raise AssetStorageError("stored reference image failed validation") from exc
        elif record.media_type == "video/mp4":
            if len(content) < 12 or content[4:8] != b"ftyp":
                raise AssetStorageError("stored video container failed validation")
        else:
            raise AssetStorageError("stored media type is not supported")
        return record, content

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
        if self._audit is not None:
            self._audit.append(
                AuditEventDraft(
                    tenant_id=record.tenant_id,
                    actor_subject=context.principal.user_id,
                    action="asset.delete_requested",
                    resource_type="profile_assets",
                    resource_id=record.profile_id,
                    metadata={
                        "asset_id": asset_id,
                        "content_sha256": record.content_sha256,
                    },
                ),
                context,
            )
        self._objects.delete(record.object_key)
        self._metadata.delete(asset_id, context)
        if self._audit is not None:
            self._audit.append(
                AuditEventDraft(
                    tenant_id=record.tenant_id,
                    actor_subject=context.principal.user_id,
                    action="asset.deleted",
                    resource_type="profile_assets",
                    resource_id=record.profile_id,
                    metadata={
                        "asset_id": asset_id,
                        "content_sha256": record.content_sha256,
                    },
                ),
                context,
            )
