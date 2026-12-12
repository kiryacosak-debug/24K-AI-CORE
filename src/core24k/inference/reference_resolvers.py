"""Tenant-authorized reference image resolution for native image conditioning."""
from __future__ import annotations

from io import BytesIO
from typing import Any, Protocol

from PIL import Image

from core24k.auth.session import PrincipalContext
from core24k.storage.private_assets import AssetKind, PrivateAssetService


class IdentityFeatureExtractor(Protocol):
    def extract_identity_features(self, image_bytes: bytes) -> Any: ...


class PoseKeypointExtractor(Protocol):
    def extract_pose_keypoints(self, image_bytes: bytes) -> Any: ...


class PrivateImageVisualReferenceResolver:
    """Resolve private face/pose assets into precomputed native tokenizer inputs.

    Detection and feature extraction are explicit injected dependencies. This
    class does not pretend to detect faces or estimate pose by itself.
    """

    def __init__(
        self,
        assets: PrivateAssetService,
        context: PrincipalContext,
        *,
        identity_extractor: IdentityFeatureExtractor | None = None,
        pose_extractor: PoseKeypointExtractor | None = None,
    ) -> None:
        self._assets = assets
        self._context = context
        self._identity_extractor = identity_extractor
        self._pose_extractor = pose_extractor

    @staticmethod
    def _validate_shape(value: Any, branch: str) -> None:
        shape = getattr(value, "shape", None)
        if shape is None:
            raise ValueError(f"{branch} extractor must return a tensor-like value")
        dimensions = tuple(int(part) for part in shape)
        if branch == "identity":
            if len(dimensions) not in (2, 3) or dimensions[0] != 1 or any(x <= 0 for x in dimensions[1:]):
                raise ValueError("identity features must have shape [1,D] or [1,N,D]")
        elif len(dimensions) != 3 or dimensions[0] != 1 or dimensions[1] <= 0 or dimensions[2] != 3:
            raise ValueError("pose keypoints must have shape [1,K,3]")

    def resolve_visual_inputs(self, request: Any) -> dict[str, Any]:
        if request.reference_ids:
            raise ValueError("generic reference_ids are not identity or pose conditioning")
        visual_inputs: dict[str, Any] = {}
        if request.face_reference_id:
            if self._identity_extractor is None:
                raise RuntimeError("identity feature extractor is not configured")
            _, content = self._assets.read_private_asset(
                request.face_reference_id, self._context,
                expected_kind=AssetKind.FACE_REFERENCE,
            )
            features = self._identity_extractor.extract_identity_features(content)
            self._validate_shape(features, "identity")
            visual_inputs["identity"] = features
        if request.pose_reference_id:
            if self._pose_extractor is None:
                raise RuntimeError("pose keypoint extractor is not configured")
            _, content = self._assets.read_private_asset(
                request.pose_reference_id, self._context,
                expected_kind=AssetKind.POSE_REFERENCE,
            )
            keypoints = self._pose_extractor.extract_pose_keypoints(content)
            self._validate_shape(keypoints, "pose")
            visual_inputs["pose"] = keypoints
        if not visual_inputs:
            raise ValueError("no supported visual references were supplied")
        return {"visual_inputs": visual_inputs}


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
