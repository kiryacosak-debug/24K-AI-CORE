"""Independent canonical identity and pose-anchor conditioning for native video."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import torch

from ..contracts import GenerationRequest, TaskType
from ..auth.session import PrincipalContext
from ..identity.reference_bank import IdentityReferenceBank
from ..identity.profile import CharacterIdentityProfileRegistry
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


class TenantPoseSequenceLoader(Protocol):
    """Load rights-cleared, tenant-owned frame-aligned pose keypoints."""
    def load_pose_sequence(
        self, reference_id: str, *, tenant_id: str, profile_id: str,
        frames: int, principal_context: PrincipalContext,
    ) -> torch.Tensor: ...


class VideoConditioningResolver(Protocol):
    def resolve(
        self, request: GenerationRequest, *, tenant_id: str, frames: int,
        principal_context: PrincipalContext | None = None,
    ) -> VideoConditioning: ...


class CharacterVideoConditioning:
    """Resolve canonical face identity and a pose anchor as distinct inputs.

    A single pose reference is repeated as a static anchor. A separate
    sequence loader supplies frame-varying motion keypoints when available.
    """

    def __init__(
        self,
        *,
        reference_bank: IdentityReferenceBank,
        asset_loader: TenantReferenceLoader,
        identity_extractor: AuraFaceIdentityFeatureExtractor,
        pose_extractor: WholeBodyPoseFeatureExtractor,
        pose_sequence_loader: TenantPoseSequenceLoader | None = None,
        profile_registry: CharacterIdentityProfileRegistry | None = None,
    ) -> None:
        self.reference_bank = reference_bank
        self.asset_loader = asset_loader
        self.identity_extractor = identity_extractor
        self.pose_extractor = pose_extractor
        self.pose_sequence_loader = pose_sequence_loader
        self.profile_registry = profile_registry

    def resolve(
        self, request: GenerationRequest, *, tenant_id: str, frames: int,
        principal_context: PrincipalContext | None = None,
    ) -> VideoConditioning:
        if not isinstance(tenant_id, str) or not tenant_id.strip() or len(tenant_id) > 256:
            raise PermissionError("bounded tenant scope is required")
        if principal_context is not None and principal_context.tenant.tenant_id != tenant_id:
            raise PermissionError("conditioning tenant does not match verified principal context")
        reference_bank = self.reference_bank
        profile_registry = self.profile_registry
        if principal_context is not None:
            if callable(getattr(reference_bank, "for_context", None)):
                reference_bank = reference_bank.for_context(principal_context)
            if profile_registry is not None and callable(getattr(profile_registry, "for_context", None)):
                profile_registry = profile_registry.for_context(principal_context)
        if type(frames) is not int or frames < 2:
            raise ValueError("video conditioning requires an integer frame count of at least two")
        identity = None
        pose = None
        profile = None
        if request.character_id:
            if self.profile_registry is None:
                raise RuntimeError("character identity was requested but no profile registry is configured")
            profile = profile_registry.get(request.character_id, request.identity_profile_version)
        face_reference_id = request.face_reference_id or (profile.canonical_face_reference_id if profile else None)
        pose_reference_id = request.pose_reference_id or (profile.canonical_pose_reference_id if profile else None)
        if profile and request.face_reference_id and request.face_reference_id != profile.canonical_face_reference_id:
            raise PermissionError("face reference conflicts with the selected canonical identity profile")
        if profile and profile.canonical_pose_reference_id and request.pose_reference_id and request.pose_reference_id != profile.canonical_pose_reference_id:
            raise PermissionError("pose reference conflicts with the selected canonical identity profile")
        if face_reference_id:
            try:
                face_record = reference_bank.get(face_reference_id)
            except LookupError as exc:
                raise PermissionError("face reference is not canonical and approved") from exc
            if not face_record.rights_verified or not face_record.rights_provenance.strip():
                raise PermissionError("canonical face reference lacks verified usage rights")
            if profile and face_record.character_id != profile.character_id:
                raise PermissionError("face reference belongs to a different character profile")
            asset = self.asset_loader.load(face_reference_id, tenant_id=tenant_id, principal_context=principal_context)
            asset.validate()
            if asset.reference_id != face_reference_id:
                raise PermissionError("face loader returned a different reference")
            identity = self.identity_extractor.extract_identity_features(asset.content)
            if not isinstance(identity, torch.Tensor) or tuple(identity.shape) != (1, 512) or not torch.is_floating_point(identity) or not torch.isfinite(identity).all():
                raise ValueError("identity extractor must return finite [1,512] features")
            identity = identity.detach().contiguous().unsqueeze(1)
        if request.pose_sequence_reference_id:
            if self.pose_sequence_loader is None:
                raise RuntimeError("pose sequence requested but no sequence loader is configured")
            if principal_context is None:
                raise PermissionError("pose sequence loading requires an authenticated principal context")
            pose = self.pose_sequence_loader.load_pose_sequence(
                request.pose_sequence_reference_id, tenant_id=tenant_id,
                profile_id=str(request.parameters.get("profile_id", "")),
                frames=frames, principal_context=principal_context,
            )
            if not isinstance(pose, torch.Tensor) or pose.ndim != 4 or pose.shape[0] != 1 or pose.shape[1] != frames or pose.shape[-1] != 3:
                raise ValueError("pose sequence loader must return a [1,T,K,3] tensor")
            if pose.shape[2] > 512:
                raise ValueError("pose sequence exceeded the 512-keypoint safety limit")
            if not torch.is_floating_point(pose) or not torch.isfinite(pose).all():
                raise ValueError("pose sequence must contain finite floating-point keypoints")
        elif pose_reference_id:
            try:
                pose_record = reference_bank.get(pose_reference_id)
            except LookupError as exc:
                raise PermissionError("pose reference is not canonical and approved") from exc
            if not pose_record.rights_verified or not pose_record.rights_provenance.strip():
                raise PermissionError("canonical pose reference lacks verified usage rights")
            if profile and pose_record.character_id != profile.character_id:
                raise PermissionError("pose reference belongs to a different character profile")
            asset = self.asset_loader.load(pose_reference_id, tenant_id=tenant_id, principal_context=principal_context)
            asset.validate()
            if asset.reference_id != pose_reference_id:
                raise PermissionError("pose loader returned a different reference")
            anchor = self.pose_extractor.extract_pose_keypoints(asset.content)
            if not isinstance(anchor, torch.Tensor) or anchor.ndim != 3 or anchor.shape[0] != 1 or anchor.shape[-1] != 3:
                raise ValueError("pose extractor must return a [1,keypoints,3] tensor")
            if not torch.is_floating_point(anchor) or not torch.isfinite(anchor).all():
                raise ValueError("pose anchor must contain finite floating-point keypoints")
            if anchor.shape[1] > 512:
                raise ValueError("pose extractor exceeded the 512-keypoint safety limit")
            pose = anchor.detach().unsqueeze(1).expand(-1, frames, -1, -1).contiguous()
        return VideoConditioning(
            identity_features=identity,
            pose_keypoints=pose,
            pose_mode=("sequence" if request.pose_sequence_reference_id else "repeated_anchor") if pose is not None else "none",
        )
