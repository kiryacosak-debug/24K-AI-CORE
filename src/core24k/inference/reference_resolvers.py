"""Tenant-authorized reference image resolution for native image conditioning."""
from __future__ import annotations

from io import BytesIO
from typing import Any, Mapping, Protocol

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

    def resolve_asset_references(self, references: Mapping[str, str]) -> dict[str, Any]:
        """Resolve durable asset IDs for crash recovery through authenticated private storage."""
        if not isinstance(references, Mapping) or not references:
            raise ValueError("visual asset references must be a non-empty mapping")
        if any(key not in {"face_reference_id", "pose_reference_id"} for key in references):
            raise ValueError("only face_reference_id and pose_reference_id are supported")
        visual_inputs: dict[str, Any] = {}
        if "face_reference_id" in references:
            if self._identity_extractor is None:
                raise RuntimeError("identity feature extractor is not configured")
            _, content = self._assets.read_private_asset(
                references["face_reference_id"], self._context,
                expected_kind=AssetKind.FACE_REFERENCE,
            )
            features = self._identity_extractor.extract_identity_features(content)
            self._validate_shape(features, "identity")
            visual_inputs["identity"] = features
        if "pose_reference_id" in references:
            if self._pose_extractor is None:
                raise RuntimeError("pose keypoint extractor is not configured")
            _, content = self._assets.read_private_asset(
                references["pose_reference_id"], self._context,
                expected_kind=AssetKind.POSE_REFERENCE,
            )
            keypoints = self._pose_extractor.extract_pose_keypoints(content)
            self._validate_shape(keypoints, "pose")
            visual_inputs["pose"] = keypoints
        if not visual_inputs:
            raise ValueError("no supported visual references were supplied")
        return {"visual_inputs": visual_inputs}

    def resolve_visual_inputs(self, request: Any) -> dict[str, Any]:
        if request.reference_ids and not (request.face_reference_id or request.pose_reference_id):
            raise ValueError("generic reference_ids are not identity or pose conditioning")
        references = {}
        if request.face_reference_id:
            references["face_reference_id"] = request.face_reference_id
        if request.pose_reference_id:
            references["pose_reference_id"] = request.pose_reference_id
        return self.resolve_asset_references(references)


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


class PrivateImageEditReferenceResolver:
    """Resolve a private source image and explicit user-provided edit mask.

    reference_ids must contain exactly two private assets: source first, mask
    second. The mask is grayscale; white pixels are editable and black pixels
    are protected. No automatic segmentation or guessed mask is performed.
    """

    def __init__(
        self,
        assets: PrivateAssetService,
        context: PrincipalContext,
        *,
        input_range: str = "minus_one_to_one",
    ) -> None:
        if input_range not in {"zero_to_one", "minus_one_to_one"}:
            raise ValueError("input_range must be zero_to_one or minus_one_to_one")
        self._assets = assets
        self._context = context
        self._input_range = input_range

    def resolve_edit_inputs(self, request: Any) -> dict[str, Any]:
        if len(request.reference_ids) != 2:
            raise ValueError("image edit requires exactly two references: source image and mask")
        source_id, mask_id = request.reference_ids
        _, source_bytes = self._assets.read_private_asset(source_id, self._context)
        _, mask_bytes = self._assets.read_private_asset(
            mask_id, self._context, expected_kind=AssetKind.OTHER
        )
        try:
            import numpy as np
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch and NumPy are required for image editing") from exc
        try:
            with Image.open(BytesIO(source_bytes)) as image:
                image.load()
                source = image.convert("RGB").resize(
                    (request.width, request.height), Image.Resampling.LANCZOS
                )
            with Image.open(BytesIO(mask_bytes)) as image:
                image.load()
                mask = image.convert("L").resize(
                    (request.width, request.height), Image.Resampling.NEAREST
                )
        except Exception as exc:
            raise ValueError("source image or edit mask could not be decoded") from exc

        source_array = np.asarray(source, dtype=np.float32) / 255.0
        if self._input_range == "minus_one_to_one":
            source_array = source_array * 2.0 - 1.0
        source_tensor = torch.from_numpy(source_array.copy()).permute(2, 0, 1).unsqueeze(0)
        mask_array = (np.asarray(mask, dtype=np.uint8) >= 128).astype(np.float32)
        mask_tensor = torch.from_numpy(mask_array.copy()).unsqueeze(0).unsqueeze(0)
        return {"source_images": source_tensor, "edit_mask": mask_tensor}
