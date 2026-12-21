"""Bridge native image/video artifacts into the authenticated private asset catalog."""
from __future__ import annotations

from typing import Mapping

from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.storage.private_assets import AssetKind, PrivateAssetService


class PrivateAssetArtifactStore:
    """Store encoded native outputs as private, profile-owned media assets.

    The engine must pass its authenticated PrincipalContext. Profile ownership
    and tenant checks remain enforced by PrivateAssetService; no public URL is
    created and the returned URI is an opaque private asset reference.
    """

    def __init__(self, assets: PrivateAssetService) -> None:
        if not isinstance(assets, PrivateAssetService):
            raise TypeError("assets must be a PrivateAssetService")
        self.assets = assets

    def put(
        self,
        *,
        tenant_id: str,
        content: bytes,
        media_type: str,
        metadata: Mapping[str, str],
        principal_context: PrincipalContext,
    ) -> str:
        require_same_tenant(tenant_id, principal_context)
        if type(content) is not bytes or not content or len(content) > 512 * 1024 * 1024:
            raise ValueError("native artifact content must be non-empty bytes within 512 MiB")
        if not isinstance(media_type, str) or media_type not in {"image/png", "video/mp4"}:
            raise ValueError("native artifact media type is not supported")
        if not isinstance(metadata, Mapping) or len(metadata) > 32 or any(not isinstance(k, str) or not isinstance(v, str) or len(k) > 128 or len(v) > 2048 for k, v in metadata.items()):
            raise ValueError("native artifact metadata must contain bounded string fields")
        profile_id = metadata.get("profile_id", "").strip()
        if not profile_id:
            raise ValueError("private native artifact storage requires profile_id")
        if media_type == "image/png":
            kind = AssetKind.NATIVE_IMAGE
        elif media_type == "video/mp4":
            kind = AssetKind.NATIVE_VIDEO
        else:
            raise ValueError("native artifact media type is not supported")
        record = self.assets.upload_generated_media(
            profile_id=profile_id,
            asset_kind=kind,
            content=content,
            media_type=media_type,
            context=principal_context,
        )
        return "private-asset://" + record.asset_id
