from io import BytesIO

import pytest
from PIL import Image

from core24k.storage.image_validation import ImageSanitizer, ImageValidationError


def image_bytes(fmt="PNG", size=(64, 48), *, exif=False):
    stream = BytesIO()
    image = Image.new("RGB", size, (30, 60, 90))
    if exif:
        metadata = Image.Exif()
        metadata[274] = 6
        metadata[271] = "private-camera-model"
        image.save(stream, format=fmt, exif=metadata)
    else:
        image.save(stream, format=fmt)
    return stream.getvalue()


@pytest.mark.parametrize(("fmt", "media_type"), [
    ("PNG", "image/png"),
    ("JPEG", "image/jpeg"),
    ("WEBP", "image/webp"),
])
def test_decodes_and_reencodes_supported_formats_without_metadata(fmt, media_type):
    result = ImageSanitizer().sanitize(image_bytes(fmt, exif=True))
    assert result.media_type == media_type
    assert result.width == 48 and result.height == 64  # EXIF orientation applied
    with Image.open(BytesIO(result.content)) as clean:
        assert clean.size == (48, 64)
        assert not clean.getexif()
        assert "private-camera-model" not in str(clean.info)


def test_rejects_mime_magic_mismatch_and_truncated_image():
    sanitizer = ImageSanitizer()
    with pytest.raises(ImageValidationError):
        sanitizer.sanitize(b"\\x89PNG\\r\\n\\x1a\\nnot-a-real-png")
    with pytest.raises(ImageValidationError):
        sanitizer.sanitize(b"RIFF0000WEBPbroken")


def test_rejects_oversized_dimensions_and_pixel_count():
    too_wide = ImageSanitizer(max_dimension=100).sanitize
    with pytest.raises(ImageValidationError):
        too_wide(image_bytes(size=(101, 10)))
    too_many_pixels = ImageSanitizer(max_pixels=500).sanitize
    with pytest.raises(ImageValidationError):
        too_many_pixels(image_bytes(size=(32, 24)))


def test_rejects_animated_webp_or_gif():
    frames = [Image.new("RGB", (16, 16), (i, 0, 0)) for i in (0, 100)]
    stream = BytesIO()
    frames[0].save(stream, format="WEBP", save_all=True, append_images=frames[1:], duration=100, loop=0)
    with pytest.raises(ImageValidationError):
        ImageSanitizer().sanitize(stream.getvalue())


def test_rejects_empty_and_over_byte_limit():
    sanitizer = ImageSanitizer(max_bytes=32)
    with pytest.raises(ImageValidationError):
        sanitizer.sanitize(b"")
    with pytest.raises(ImageValidationError):
        sanitizer.sanitize(image_bytes())
