"""Independent canonical identity and pose-anchor conditioning for native video."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import torch

from ..contracts import GenerationRequest, TaskType
from ..identity.reference_bank import IdentityReferenceBank
from ..inference.vision_adapters import (
    AuraFaceIdentityFeatureExtractor,
    WholeBodyPoseFeatureExtractor,
)
from .image_references import TenantReferenceLoader


@dataclass(frozen=True)
class VideoConditioning:
    identity_features: torch.Tensor | None = None
    pose_keypoints: torch.Tensor | None = None
    pose_mode: str = "none"


class VideoConditioningResolver(Protocol):
    def resolve(
        self, request: GenerationRequest, *, tenant_id: str, frames: int,
    ) -> VideoConditioning: ...


class CharacterVideoConditioning:
    """Resolve canonical face identity and a pose anchor as distinct inputs.

    A single pose reference is an anchor and is repeated over the requested
    timeline. It is not represented as a captured motion sequence; a future
    sequence adapter can supply frame-varying keypoints through this contract.
    """

    def __init__(
        self,
        *,
        reference_bank: IdentityReferenceBank,
        asset_loader: TenantReferenceLoader,
        identity_extractor: AuraFaceIdentityFeatureExtractor,
        pose_extractor: WholeBodyPoseFeatureExtractor,
    ) -> None:
        self.reference_bank = reference_bank
        self.asset_loader = asset_loader
        self.identity_extractor = identity_extractor
        self.pose_extractor = pose_extractor

    def resolve(
        self, request: GenerationRequest, *, tenant_id: str, frames: int,
    ) -> VideoConditioning:
        if not tenant_id.strip():
            raise PermissionError("tenant scope is required")
        if frames < 2:
            raise ValueError("video conditioning requires at least two frames")
        identity = None
        pose = None
        if request.face_reference_id:
            try:
                self.reference_bank.get(request.face_reference_id)
            except LookupError as exc:
                raise PermissionError("face reference is not canonical and approved") from exc
            asset = self.asset_loader.load(request.face_reference_id, tenant_id=tenant_id)
            asset.validate()
            if asset.reference_id != request.face_reference_id:
                raise PermissionError("face loader returned a different reference")
            identity = self.identity_extractor.extract_identity_features(asset.content)
            if tuple(identity.shape) != (1, 512) or not torch.isfinite(identity).all():
                raise ValueError("identity extractor must return finite [1,512] features")
            identity = identity.unsqueeze(1)
        if request.pose_reference_id:
            asset = self.asset_loader.load(request.pose_reference_id, tenant_id=tenant_id)
            asset.validate()
            if asset.reference_id != request.pose_reference_id:
                raise PermissionError("pose loader returned a different reference")
            anchor = self.pose_extractor.extract_pose_keypoints(asset.content)
            if anchor.ndim != 3 or anchor.shape[0] != 1 or anchor.shape[-1] != 3:
                raise ValueError("pose extractor must return [1,keypoints,3]")
            if not torch.isfinite(anchor).all():
                raise ValueError("pose anchor contains non-finite keypoints")
            pose = anchor.unsqueeze(1).expand(-1, frames, -1, -1).contiguous()
        return VideoConditioning(
            identity_features=identity,
            pose_keypoints=pose,
            pose_mode="repeated_anchor" if pose is not None else "none",
        )
