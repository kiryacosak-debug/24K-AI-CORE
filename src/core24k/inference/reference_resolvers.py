"""Tenant-authorized reference image resolution for image-to-video pipelines."""
from __future__ import annotations

from io import BytesIO
from typing import Any

from PIL import Image

from core24k.auth.session import PrincipalContext
from core24k.storage.private_assets import AssetKind, PrivateAssetService


class PrivateVideoReferenceResolver:
    """Load private image references as RGB PIL images after ownership and kind checks.

    The resolver never accepts URLs or filesystem paths from a generation request.
    All bytes are retrieved through PrivateAssetService using the verified caller.
    """

    def __init__(self, assets: PrivateAssetService, context: PrincipalContext) -> None:
        self._assets = assets
        self._context = context

    def _load(self, asset_id: str, expected_kind: AssetKind | None) -> Image.Image:
        _, content = self._assets.read_private_asset(
            asset_id, self._context, expected_kind=expected_kind
        )
        try:
            with Image.open(BytesIO(content)) as decoded:
                decoded.load()
                return decoded.convert("RGB").copy()
        except Exception as exc:
            raise ValueError("authorized reference could not be decoded") from exc

    def resolve_video_inputs(self, request: Any) -> dict[str, Any]:
        references: list[Image.Image] = []
        if request.reference_ids:
            for asset_id in request.reference_ids:
                references.append(self._load(asset_id, None))
        if request.face_reference_id:
            references.append(
                self._load(request.face_reference_id, AssetKind.FACE_REFERENCE)
            )
        if request.pose_reference_id:
            references.append(
                self._load(request.pose_reference_id, AssetKind.POSE_REFERENCE)
            )
        if not references:
            raise ValueError("video request contains no resolvable image references")
        return {"reference_images": references}
