"""Mask-bound edit contracts and protected-region validation."""
from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class EditRegion:
    width: int
    height: int
    mask: bytes
    protected_region_tolerance: int = 0

    def validate(self) -> None:
        if type(self.width) is not int or type(self.height) is not int or self.width <= 0 or self.height <= 0:
            raise ValueError("edit dimensions must be positive")
        if len(self.mask) != self.width * self.height:
            raise ValueError("mask must contain exactly width*height values")
        if any(value not in (0, 1, 255) for value in self.mask):
            raise ValueError("mask values must be 0, 1, or 255")
        if type(self.mask) is not bytes:
            raise TypeError("mask must be an immutable bytes buffer")
        if type(self.protected_region_tolerance) is not int or self.protected_region_tolerance < 0:
            raise ValueError("tolerance cannot be negative")

def protected_pixel_mismatch(original: bytes, edited: bytes, region: EditRegion,
                             channels: int = 3) -> int:
    region.validate()
    if type(channels) is not int or not 1 <= channels <= 4:
        raise ValueError("channels must be an integer from 1 to 4")
    if type(original) is not bytes or type(edited) is not bytes:
        raise TypeError("original and edited buffers must be bytes")
    expected = region.width * region.height * channels
    if len(original) != expected or len(edited) != expected:
        raise ValueError("image buffers do not match declared dimensions")
    mismatches = 0
    for pixel, mask_value in enumerate(region.mask):
        if mask_value == 0:
            start = pixel * channels
            if original[start:start+channels] != edited[start:start+channels]:
                mismatches += 1
    return mismatches
