"""Tensor bridge between native inference and authenticated private image assets."""
from __future__ import annotations

from io import BytesIO
from typing import Any

import torch
from PIL import Image
from torch import Tensor

from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.jobs.worker import BackendFailure
from core24k.storage.private_assets import AssetKind, AssetStorageError, PrivateAssetService


class PrivateTensorAssetStore:
    """Convert native tensors to/from the existing tenant-scoped image service.

    Inputs and outputs use RGB float tensors in CHW layout and [-1, 1] range.
    Generated images are attached to the job's already-authorized profile.
    """

    def __init__(self, service: PrivateAssetService) -> None:
        self.service = service

    @staticmethod
    def _context(value: object) -> PrincipalContext:
        if not isinstance(value, PrincipalContext):
            raise BackendFailure("asset_context_invalid", retryable=False)
        return value

    def load_image(self, asset_ref: str, *, context: object) -> Tensor:
        principal = self._context(context)
        try:
            _record, content = self.service.read_private_asset(asset_ref, principal)
            with Image.open(BytesIO(content)) as image:
                rgb = image.convert("RGB")
                import numpy as np
                pixels = np.asarray(rgb, dtype=np.float32).copy() / 127.5 - 1.0
            return torch.from_numpy(pixels).permute(2, 0, 1).contiguous()
        except (AssetStorageError, PermissionError, KeyError, ValueError) as exc:
            raise BackendFailure("source_asset_unavailable", retryable=False) from exc
        except Exception as exc:
            raise BackendFailure("source_asset_decode_failed", retryable=False) from exc

    def save_image(
        self, image: Tensor, *, profile_id: str, context: object
    ) -> str:
        principal = self._context(context)
        if image.ndim != 3 or image.shape[0] != 3 or not bool(torch.isfinite(image).all()):
            raise BackendFailure("generated_image_invalid", retryable=False)
        if image.shape[1] < 1 or image.shape[2] < 1:
            raise BackendFailure("generated_image_invalid", retryable=False)
        pixels = (
            image.detach().to(device="cpu", dtype=torch.float32)
            .clamp(-1, 1).add(1).mul(127.5).round().to(torch.uint8)
            .permute(1, 2, 0).contiguous().numpy()
        )
        output = BytesIO()
        Image.fromarray(pixels, mode="RGB").save(output, format="PNG", optimize=True)
        try:
            record = self.service.upload(
                profile_id=profile_id,
                asset_kind=AssetKind.OTHER,
                content=output.getvalue(),
                context=principal,
            )
            return record.asset_id
        except (AssetStorageError, PermissionError, KeyError, ValueError) as exc:
            raise BackendFailure("generated_asset_save_failed") from exc

    def save_video(
        self, frames: Tensor, *, fps: int, profile_id: str, context: object
    ) -> str:
        self._context(context)
        raise BackendFailure("native_video_asset_encoder_unavailable", retryable=False)
