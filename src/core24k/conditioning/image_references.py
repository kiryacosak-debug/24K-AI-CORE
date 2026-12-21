"""Resolve face and pose references independently into Flow-DiT visual inputs."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from ..contracts import GenerationRequest
from ..auth.session import PrincipalContext
from ..engines.native_image import ImageConditioning
from ..identity.reference_bank import IdentityReferenceBank
from ..identity.profile import CharacterIdentityProfileRegistry
from ..inference.vision_adapters import (
    AuraFaceIdentityFeatureExtractor,
    WholeBodyPoseFeatureExtractor,
)


@dataclass(frozen=True)
class ReferenceAsset:
    reference_id: str
    content: bytes
    rights_verified: bool
    provenance: str

    def validate(self) -> None:
        if not isinstance(self.reference_id, str) or not self.reference_id.strip():
            raise ValueError("reference asset ID is required")
        if type(self.content) is not bytes or not self.content or len(self.content) > 50 * 1024 * 1024:
            raise ValueError("reference asset content must be non-empty bytes")
        if type(self.rights_verified) is not bool or not self.rights_verified:
            raise PermissionError("reference asset rights are not verified")
        if not isinstance(self.provenance, str) or not self.provenance.strip():
            raise ValueError("reference asset provenance is required")


class TenantReferenceLoader(Protocol):
    """Load a reference only after checking that it belongs to the requested tenant."""
    def load(self, reference_id: str, *, tenant_id: str, principal_context: PrincipalContext | None = None) -> ReferenceAsset: ...


class CharacterReferenceConditioning:
    """Map explicit face/pose references to separately named visual model branches.

    The face reference is never reused as a pose reference, or vice versa.
    Canonical face references must already exist in the immutable reference bank.
    """

    def __init__(
        self,
        *,
        reference_bank: IdentityReferenceBank,
        asset_loader: TenantReferenceLoader,
        identity_extractor: AuraFaceIdentityFeatureExtractor,
        pose_extractor: WholeBodyPoseFeatureExtractor,
        identity_branch: str = "identity",
        pose_branch: str = "pose",
        profile_registry: CharacterIdentityProfileRegistry | None = None,
    ) -> None:
        if not identity_branch.strip() or not pose_branch.strip():
            raise ValueError("visual branch names are required")
        if identity_branch == pose_branch:
            raise ValueError("identity and pose must use distinct visual branches")
        self.reference_bank = reference_bank
        self.asset_loader = asset_loader
        self.identity_extractor = identity_extractor
        self.pose_extractor = pose_extractor
        self.identity_branch = identity_branch
        self.pose_branch = pose_branch
        self.profile_registry = profile_registry

    def resolve(self, request: GenerationRequest, *, tenant_id: str, principal_context: PrincipalContext | None = None) -> ImageConditioning:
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
        visual_inputs: dict[str, Any] = {}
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
                raise PermissionError(
                    "face reference is not an approved canonical reference"
                ) from exc
            if not face_record.rights_verified or not face_record.rights_provenance.strip():
                raise PermissionError("canonical face reference lacks verified usage rights")
            if profile and face_record.character_id != profile.character_id:
                raise PermissionError("face reference belongs to a different character profile")
            asset = self.asset_loader.load(face_reference_id, tenant_id=tenant_id, principal_context=principal_context)
            asset.validate()
            if asset.reference_id != face_reference_id:
                raise PermissionError("reference loader returned a different face asset")
            import torch
            embedding = self.identity_extractor.extract_identity_features(asset.content)
            if not isinstance(embedding, torch.Tensor) or tuple(embedding.shape) != (1, 512):
                raise ValueError("identity extractor must return a [1,512] tensor")
            if not torch.is_floating_point(embedding) or not torch.isfinite(embedding).all():
                raise ValueError("identity embedding must contain finite floating-point values")
            if embedding.device.type != "cpu" and not embedding.is_cuda:
                raise ValueError("identity embedding must use a supported tensor device")
            visual_inputs[self.identity_branch] = embedding.detach().contiguous().unsqueeze(1)
        if pose_reference_id:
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
                raise PermissionError("reference loader returned a different pose asset")
            import torch
            keypoints = self.pose_extractor.extract_pose_keypoints(asset.content)
            if not isinstance(keypoints, torch.Tensor) or keypoints.ndim != 3 or keypoints.shape[0] != 1 or keypoints.shape[2] != 3:
                raise ValueError("pose extractor must return a [1,keypoints,3] tensor")
            if not torch.is_floating_point(keypoints) or not torch.isfinite(keypoints).all():
                raise ValueError("pose keypoints must contain finite floating-point values")
            if keypoints.shape[1] > 512:
                raise ValueError("pose extractor exceeded the 512-keypoint safety limit")
            visual_inputs[self.pose_branch] = keypoints.detach().contiguous()
        return ImageConditioning(visual_inputs=visual_inputs)

