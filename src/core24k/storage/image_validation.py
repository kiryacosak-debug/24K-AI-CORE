"""Safe image decoding, dimension limits, orientation normalization and metadata stripping."""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError


@dataclass(frozen=True)
class SanitizedImage:
    content: bytes
    media_type: str
    width: int
    height: int
    original_format: str


class ImageValidationError(ValueError):
    """Raised when image bytes cannot be safely decoded and normalized."""


class ImageSanitizer:
    ALLOWED_FORMATS = {
        "PNG": ("image/png", "PNG"),
        "JPEG": ("image/jpeg", "JPEG"),
        "WEBP": ("image/webp", "WEBP"),
    }

    def __init__(
        self,
        *,
        max_bytes: int = 20 * 1024 * 1024,
        max_dimension: int = 10_000,
        max_pixels: int = 40_000_000,
    ) -> None:
        if (any(type(value) is not int or value <= 0 for value in (max_bytes, max_dimension, max_pixels))
                or max_bytes > 64 * 1024 * 1024 or max_dimension > 12_000 or max_pixels > 100_000_000):
            raise ValueError("image limits must be positive integers within absolute safety ceilings")
        self.max_bytes = max_bytes
        self.max_dimension = max_dimension
        self.max_pixels = max_pixels

    def sanitize(self, content: bytes) -> SanitizedImage:
        if type(content) is not bytes or not content:
            raise ImageValidationError("image content must be non-empty bytes")
        if len(content) > self.max_bytes:
            raise ImageValidationError("image exceeds the upload byte limit")

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(BytesIO(content)) as probe:
                    original_format = (probe.format or "").upper()
                    if original_format not in self.ALLOWED_FORMATS:
                        raise ImageValidationError("only PNG, JPEG, and WebP images are accepted")
                    if getattr(probe, "n_frames", 1) != 1:
                        raise ImageValidationError("animated images are not accepted as references")
                    width, height = probe.size
                    self._check_dimensions(width, height)
                    probe.verify()

                with Image.open(BytesIO(content)) as decoded:
                    if (decoded.format or "").upper() != original_format:
                        raise ImageValidationError("image format changed during decoding")
                    decoded.load()
                    oriented = ImageOps.exif_transpose(decoded)
                    if oriented.size != (width, height):
                        width, height = oriented.size
                        self._check_dimensions(width, height)
                    has_alpha = "A" in oriented.getbands() or "transparency" in oriented.info
                    mode = "RGBA" if has_alpha else "RGB"
                    clean = oriented.convert(mode)
                    # Construct a fresh pixel-only image so EXIF, ICC, comments,
                    # thumbnails and arbitrary ancillary metadata are not copied.
                    clean_pixels = Image.frombytes(mode, clean.size, clean.tobytes())
                    output = BytesIO()
                    clean_pixels.save(
                        output,
                        format=self.ALLOWED_FORMATS[original_format][1],
                        optimize=True,
                        quality=95 if original_format in ("JPEG", "WEBP") else None,
                    )
                    normalized = output.getvalue()
                    if len(normalized) > self.max_bytes:
                        raise ImageValidationError("normalized image exceeds the upload byte limit")
                    return SanitizedImage(
                        content=normalized,
                        media_type=self.ALLOWED_FORMATS[original_format][0],
                        width=width,
                        height=height,
                        original_format=original_format,
                    )
        except ImageValidationError:
            raise
        except (
            UnidentifiedImageError,
            OSError,
            ValueError,
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
        ) as exc:
            raise ImageValidationError("image is malformed or unsafe to decode") from exc

    def _check_dimensions(self, width: int, height: int) -> None:
        if width <= 0 or height <= 0:
            raise ImageValidationError("image dimensions are invalid")
        if width > self.max_dimension or height > self.max_dimension:
            raise ImageValidationError("image dimension exceeds the configured limit")
        if width * height > self.max_pixels:
            raise ImageValidationError("image pixel count exceeds the configured limit")
