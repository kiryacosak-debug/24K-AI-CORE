"""Safe, deterministic image normalization for the multimodal input boundary.

Only caller-supplied bytes are decoded. This module never fetches URLs,
executes embedded content, or trusts filename extensions/MIME headers.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError


DEFAULT_MAX_BYTES = 25 * 1024 * 1024
DEFAULT_MAX_PIXELS = 40_000_000
_ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}


class MediaPreprocessingError(ValueError):
    """Raised when an uploaded image is invalid or outside resource limits."""


@dataclass(frozen=True)
class NormalizedImage:
    data: bytes
    mime_type: str
    sha256: str
    width: int
    height: int
    source_format: str


class ImagePreprocessor:
    """Decode and normalize an image into orientation-correct RGB PNG bytes."""

    def __init__(
        self,
        *,
        max_bytes: int = DEFAULT_MAX_BYTES,
        max_pixels: int = DEFAULT_MAX_PIXELS,
    ) -> None:
        if type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError("max_bytes must be a positive integer")
        if type(max_pixels) is not int or max_pixels <= 0:
            raise ValueError("max_pixels must be a positive integer")
        self.max_bytes = max_bytes
        self.max_pixels = max_pixels

    def normalize(self, data: bytes) -> NormalizedImage:
        if not isinstance(data, bytes) or not data:
            raise MediaPreprocessingError("image upload must contain bytes")
        if len(data) > self.max_bytes:
            raise MediaPreprocessingError("image upload exceeds the byte limit")

        try:
            with Image.open(BytesIO(data)) as source:
                source_format = (source.format or "").upper()
                if source_format not in _ALLOWED_FORMATS:
                    raise MediaPreprocessingError("unsupported image format")
                if getattr(source, "n_frames", 1) != 1:
                    raise MediaPreprocessingError("animated images are not accepted")
                width, height = source.size
                if width <= 0 or height <= 0 or width * height > self.max_pixels:
                    raise MediaPreprocessingError("image dimensions exceed the pixel limit")
                source.verify()

            with Image.open(BytesIO(data)) as source:
                image = ImageOps.exif_transpose(source)
                image.load()
                if image.width * image.height > self.max_pixels:
                    raise MediaPreprocessingError("oriented image exceeds the pixel limit")
                normalized = image.convert("RGB")
                output = BytesIO()
                normalized.save(output, format="PNG", optimize=False)
                encoded = output.getvalue()
        except MediaPreprocessingError:
            raise
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
            raise MediaPreprocessingError("image could not be decoded safely") from exc

        return NormalizedImage(
            data=encoded,
            mime_type="image/png",
            sha256=sha256(encoded).hexdigest(),
            width=normalized.width,
            height=normalized.height,
            source_format=source_format,
        )
