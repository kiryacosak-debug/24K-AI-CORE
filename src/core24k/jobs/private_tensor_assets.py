"""Tensor bridge between native inference and authenticated private image assets."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import tempfile

import imageio_ffmpeg
import torch
from PIL import Image
from torch import Tensor

from core24k.auth.session import PrincipalContext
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
            record = self.service.upload_generated_media(
                profile_id=profile_id,
                asset_kind=AssetKind.NATIVE_IMAGE,
                content=output.getvalue(),
                media_type="image/png",
                context=principal,
            )
            return record.asset_id
        except (AssetStorageError, PermissionError, KeyError, ValueError) as exc:
            raise BackendFailure("generated_asset_save_failed") from exc

    def save_video(
        self, frames: Tensor, *, fps: int, profile_id: str, context: object
    ) -> str:
        principal = self._context(context)
        if not isinstance(fps, int) or isinstance(fps, bool) or not 1 <= fps <= 60:
            raise BackendFailure("invalid_video_fps", retryable=False)
        if frames.ndim != 4 or frames.shape[1] != 3 or frames.shape[0] < 1:
            raise BackendFailure("generated_video_invalid", retryable=False)
        if not bool(torch.isfinite(frames).all()):
            raise BackendFailure("generated_video_invalid", retryable=False)
        count, _channels, height, width = frames.shape
        if min(count, height, width) < 1 or max(height, width) > 4096:
            raise BackendFailure("generated_video_invalid", retryable=False)
        try:
            with tempfile.TemporaryDirectory(prefix="24k-video-") as directory:
                path = Path(directory) / "native-output.mp4"
                writer = imageio_ffmpeg.write_frames(
                    str(path), (width, height), fps=fps, codec="libx264",
                    pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
                    macro_block_size=1, quality=8,
                )
                next(writer)
                pixels = (
                    frames.detach().to(device="cpu", dtype=torch.float32)
                    .clamp(-1, 1).add(1).mul(127.5).round().to(torch.uint8)
                    .permute(0, 2, 3, 1).contiguous().numpy()
                )
                try:
                    for frame in pixels:
                        writer.send(frame.tobytes())
                finally:
                    writer.close()
                content = path.read_bytes()
            record = self.service.upload_generated_media(
                profile_id=profile_id, asset_kind=AssetKind.NATIVE_VIDEO,
                content=content, media_type="video/mp4", context=principal,
            )
            return record.asset_id
        except BackendFailure:
            raise
        except (AssetStorageError, PermissionError, KeyError, ValueError) as exc:
            raise BackendFailure("generated_video_save_failed", retryable=False) from exc
        except Exception as exc:
            raise BackendFailure("native_video_encoding_failed", retryable=False) from exc
