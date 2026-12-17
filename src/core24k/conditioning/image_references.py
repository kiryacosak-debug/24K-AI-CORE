"""Resolve face and pose references independently into Flow-DiT visual inputs."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from ..contracts import GenerationRequest
from ..engines.native_image import ImageConditioning
from ..identity.reference_bank import IdentityReferenceBank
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
        if not self.reference_id.strip() or not self.content:
            raise ValueError("reference asset ID and bytes are required")
        if not self.rights_verified:
            raise PermissionError("reference asset rights are not verified")
        if not self.provenance.strip():
            raise ValueError("reference asset provenance is required")


class TenantReferenceLoader(Protocol):
    """Load a reference only after checking that it belongs to the requested tenant."""
    def load(self, reference_id: str, *, tenant_id: str) -> ReferenceAsset: ...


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

    def resolve(self, request: GenerationRequest, *, tenant_id: str) -> ImageConditioning:
        if not tenant_id.strip():
            raise PermissionError("tenant scope is required")
        visual_inputs: dict[str, Any] = {}
        if request.face_reference_id:
            canonical = {
                ref.reference_id: ref
                for refs in (self.reference_bank.for_character(character_id)
                             for character_id in self._character_ids())
                for ref in refs
            }
            if request.face_reference_id not in canonical:
                raise PermissionError("face reference is not an approved canonical reference")
            asset = self.asset_loader.load(request.face_reference_id, tenant_id=tenant_id)
            asset.validate()
            if asset.reference_id != request.face_reference_id:
                raise PermissionError("reference loader returned a different face asset")
            embedding = self.identity_extractor.extract_identity_features(asset.content)
            if tuple(embedding.shape) != (1, 512):
                raise ValueError("identity extractor must return a [1,512] embedding")
            visual_inputs[self.identity_branch] = embedding.unsqueeze(1)
        if request.pose_reference_id:
            asset = self.asset_loader.load(request.pose_reference_id, tenant_id=tenant_id)
            asset.validate()
            if asset.reference_id != request.pose_reference_id:
                raise PermissionError("reference loader returned a different pose asset")
            keypoints = self.pose_extractor.extract_pose_keypoints(asset.content)
            if len(keypoints.shape) != 3 or keypoints.shape[0] != 1 or keypoints.shape[2] != 3:
                raise ValueError("pose extractor must return [1,keypoints,3]")
            visual_inputs[self.pose_branch] = keypoints
        return ImageConditioning(visual_inputs=visual_inputs)

    def _character_ids(self) -> tuple[str, ...]:
        """Enumerate only character IDs present in the explicit canonical bank."""
        refs = getattr(self.reference_bank, "_references", None)
        if not isinstance(refs, dict):
            raise RuntimeError("reference bank does not expose a safe enumeration contract")
        return tuple(sorted({ref.character_id for ref in refs.values()}))
