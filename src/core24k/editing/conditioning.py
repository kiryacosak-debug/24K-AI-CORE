"""Tenant-bound source-image and binary-mask conditioning for precision edits."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import torch

from ..contracts import GenerationRequest, TaskType
from ..auth.session import PrincipalContext
from ..engines.native_image import ImageConditioning, ImageConditioningResolver
from ..editing.preservation import EditRegion


@dataclass(frozen=True)
class EditSource:
    reference_id: str
    pixels: torch.Tensor
    width: int
    height: int
    channels: int
    rights_verified: bool
    provenance: str
    profile_id: str = ""


@dataclass(frozen=True)
class EditMask:
    reference_id: str
    values: torch.Tensor
    width: int
    height: int
    profile_id: str = ""


class TenantEditAssetLoader(Protocol):
    """Return decoded, bounded RGB pixels and a binary editable-region mask."""
    def load_source(self, reference_id: str, *, tenant_id: str, principal_context: PrincipalContext | None = None) -> EditSource: ...
    def load_mask(self, reference_id: str, *, tenant_id: str, principal_context: PrincipalContext | None = None) -> EditMask: ...


class PrecisionEditConditioning:
    """Compose optional character conditioning with tenant-owned source + mask.

    Mask convention is explicit and matches ImageGenerationPipeline:
    1 = editable, 0 = protected. The pipeline composites protected source pixels
    back after decoding, so those pixels are preserved exactly.
    """

    def __init__(
        self,
        *,
        asset_loader: TenantEditAssetLoader,
        reference_conditioning: ImageConditioningResolver | None = None,
        max_pixels: int = 16_777_216,
        input_range: str = "zero_to_one",
    ) -> None:
        if not callable(getattr(asset_loader, "load_source", None)) or not callable(
            getattr(asset_loader, "load_mask", None)
        ):
            raise TypeError("asset loader must implement source and mask loading")
        if type(max_pixels) is not int or not 1 <= max_pixels <= 16_777_216:
            raise ValueError("max_pixels must be positive")
        self.asset_loader = asset_loader
        self.reference_conditioning = reference_conditioning
        if input_range not in ("zero_to_one", "minus_one_to_one"):
            raise ValueError("input_range must be zero_to_one or minus_one_to_one")
        self.max_pixels = max_pixels
        self.input_range = input_range

    def resolve(self, request: GenerationRequest, *, tenant_id: str, principal_context: PrincipalContext | None = None) -> ImageConditioning:
        if not isinstance(tenant_id, str) or not tenant_id.strip() or len(tenant_id) > 256:
            raise PermissionError("bounded tenant scope is required")
        if principal_context is not None and principal_context.tenant.tenant_id != tenant_id:
            raise PermissionError("edit conditioning tenant does not match verified principal context")
        if self.reference_conditioning is None and (
            request.face_reference_id or request.pose_reference_id or request.character_id
        ):
            raise RuntimeError("identity references require a canonical image conditioning resolver")
        base = (
            self.reference_conditioning.resolve(request, tenant_id=tenant_id, principal_context=principal_context)
            if self.reference_conditioning is not None
            else ImageConditioning()
        )
        if request.task is not TaskType.IMAGE_EDIT:
            return base
        if len(request.reference_ids) != 2:
            raise ValueError("image edit requires [source_image_reference_id, edit_mask_reference_id]")
        source_id, mask_id = request.reference_ids
        if not source_id or not mask_id or source_id == mask_id:
            raise ValueError("source image and edit mask must be distinct references")
        source = self.asset_loader.load_source(source_id, tenant_id=tenant_id, principal_context=principal_context)
        mask = self.asset_loader.load_mask(mask_id, tenant_id=tenant_id, principal_context=principal_context)
        if source.reference_id != source_id or mask.reference_id != mask_id:
            raise PermissionError("edit asset loader returned a different reference")
        if bool(source.profile_id) != bool(mask.profile_id):
            raise PermissionError("source image and edit mask must both declare the private profile scope")
        if source.profile_id and mask.profile_id and source.profile_id != mask.profile_id:
            raise PermissionError("source image and edit mask must belong to the same private profile")
        rights_verified = request.parameters.get("source_rights_verified") is True
        rights_provenance = request.parameters.get("source_rights_provenance", "")
        if not rights_verified or not isinstance(rights_provenance, str) or not rights_provenance.strip():
            raise PermissionError("explicit source image rights confirmation and provenance are required")
        if not source.provenance.strip():
            raise PermissionError("source image asset provenance is unavailable")
        if (type(source.width) is not int or type(source.height) is not int
                or type(source.channels) is not int or source.width <= 0 or source.height <= 0):
            raise ValueError("source dimensions and channel count must be positive integers")
        if type(source.rights_verified) is not bool or not source.rights_verified:
            raise PermissionError("edit source asset must carry verified usage rights")
        if not isinstance(source.pixels, torch.Tensor) or not isinstance(mask.values, torch.Tensor):
            raise TypeError("source pixels and edit mask must be tensors")
        if source.width != request.width or source.height != request.height:
            raise ValueError("source image dimensions must match requested output dimensions")
        if source.width * source.height > self.max_pixels:
            raise ValueError("source image exceeds configured pixel limit")
        if source.channels != 3 or source.pixels.shape != (1, 3, source.height, source.width):
            raise ValueError("source pixels must have shape [1,3,H,W]")
        if mask.width != source.width or mask.height != source.height:
            raise ValueError("edit mask dimensions must match source image")
        if mask.values.shape != (1, 1, source.height, source.width):
            raise ValueError("edit mask must have shape [1,1,H,W]")
        if not torch.is_floating_point(source.pixels) or not torch.isfinite(source.pixels).all():
            raise ValueError("source pixels must be finite floating point values")
        if not torch.is_floating_point(mask.values) or not torch.isfinite(mask.values).all():
            raise ValueError("edit mask must be finite floating point values")
        low, high = ((0.0, 1.0) if self.input_range == "zero_to_one" else (-1.0, 1.0))
        if torch.any((source.pixels < low) | (source.pixels > high)):
            raise ValueError(f"source pixels must be normalized to [{low},{high}]")
        if torch.any((mask.values != 0) & (mask.values != 1)):
            raise ValueError("edit mask must be binary: 1=editable, 0=protected")
        EditRegion(
            width=source.width,
            height=source.height,
            mask=bytes(mask.values.detach().to(device="cpu", dtype=torch.uint8).reshape(-1).tolist()),
        ).validate()
        return ImageConditioning(
            visual_inputs=base.visual_inputs,
            visual_contexts=base.visual_contexts,
            visual_masks=base.visual_masks,
            source_images=source.pixels,
            edit_mask=mask.values,
        )
