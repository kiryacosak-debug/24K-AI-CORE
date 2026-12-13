"""Multi-scale image micro-detail diagnostics.

These are signal-quality measurements, not semantic detectors. They can report
sharpness, local contrast, high-frequency energy, clipping and spatial coverage,
but cannot identify a pore, hair strand, eyelash or material without a trained
semantic model. Thresholds must be calibrated for the camera/render pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Mapping


@dataclass(frozen=True)
class MicroDetailMetrics:
    width: int
    height: int
    luminance_std: float
    gradient_energy: float
    laplacian_variance: float
    clipped_fraction: float
    tile_detail_mean: float
    tile_detail_cv: float
    analyzed_tiles: int


@dataclass(frozen=True)
class MicroDetailReport:
    accepted: bool
    metrics: MicroDetailMetrics
    hard_failures: tuple[str, ...]
    warnings: tuple[str, ...]


def _to_float_rgb(image: Any) -> Any:
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("install the 'vision' extra to analyze image pixels") from exc
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError("image must be an HxWx3 or HxWx4 RGB array")
    if array.shape[0] < 2 or array.shape[1] < 2:
        raise ValueError("image must be at least 2x2 pixels")
    if not np.isfinite(array).all():
        raise ValueError("image contains non-finite pixel values")
    array = array[..., :3].astype(np.float32)
    if array.max() > 1.0 or array.min() < 0.0:
        if array.min() < 0.0 or array.max() > 255.0:
            raise ValueError("pixel values must be in [0,1] or [0,255]")
        array /= 255.0
    return np.clip(array, 0.0, 1.0)


def _metrics(rgb: Any, *, tile_grid: int) -> MicroDetailMetrics:
    import numpy as np

    height, width = rgb.shape[:2]
    # Rec. 709 luminance; diagnostics remain independent of any learned model.
    gray = rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722
    dx = np.diff(gray, axis=1)
    dy = np.diff(gray, axis=0)
    gradient_energy = float((np.mean(dx * dx) + np.mean(dy * dy)) / 2.0)
    padded = np.pad(gray, 1, mode="edge")
    laplacian = (
        padded[:-2, 1:-1] + padded[2:, 1:-1]
        + padded[1:-1, :-2] + padded[1:-1, 2:]
        - 4.0 * gray
    )
    laplacian_variance = float(np.var(laplacian))
    clipped = np.any((rgb <= 1.0 / 255.0) | (rgb >= 254.0 / 255.0), axis=2)
    clipped_fraction = float(np.mean(clipped))

    tile_values = []
    rows = min(tile_grid, height)
    cols = min(tile_grid, width)
    for row in range(rows):
        y0, y1 = row * height // rows, (row + 1) * height // rows
        for col in range(cols):
            x0, x1 = col * width // cols, (col + 1) * width // cols
            tile = gray[y0:y1, x0:x1]
            if tile.shape[0] >= 2 and tile.shape[1] >= 2:
                tx, ty = np.diff(tile, axis=1), np.diff(tile, axis=0)
                tile_values.append(float((np.mean(tx * tx) + np.mean(ty * ty)) / 2.0))
    tile_mean = float(np.mean(tile_values)) if tile_values else 0.0
    tile_cv = (
        float(np.std(tile_values) / max(tile_mean, 1e-8))
        if tile_values else 0.0
    )
    return MicroDetailMetrics(
        width, height, float(np.std(gray)), gradient_energy,
        laplacian_variance, clipped_fraction, tile_mean, tile_cv,
        len(tile_values),
    )


def analyze_microdetail(
    image_rgb: Any,
    *,
    min_dimension: int = 256,
    max_clipped_fraction: float = 0.08,
    tile_grid: int = 4,
) -> MicroDetailReport:
    """Analyze a full image or a supplied semantic crop (skin, hair, eye, fabric).

    Crop selection is the caller's responsibility. The function deliberately
    does not label regions or claim that high-frequency energy equals realism.
    """
    if min_dimension < 2:
        raise ValueError("min_dimension must be at least 2")
    if not isfinite(max_clipped_fraction) or not 0 <= max_clipped_fraction <= 1:
        raise ValueError("max_clipped_fraction must be in [0,1]")
    if tile_grid < 1 or tile_grid > 32:
        raise ValueError("tile_grid must be in [1,32]")
    rgb = _to_float_rgb(image_rgb)
    metrics = _metrics(rgb, tile_grid=tile_grid)
    failures: list[str] = []
    warnings: list[str] = []
    if min(metrics.width, metrics.height) < min_dimension:
        failures.append("image or crop resolution is below the configured detail floor")
    if metrics.clipped_fraction > max_clipped_fraction:
        failures.append("excessive clipped highlights or shadows")
    if metrics.laplacian_variance < 1e-6:
        warnings.append("very low high-frequency detail; image may be blurred or flat")
    if metrics.tile_detail_cv > 2.0:
        warnings.append("detail energy is highly uneven across image regions")
    if metrics.clipped_fraction > max_clipped_fraction * 0.5:
        warnings.append("clipping is approaching the configured limit")
    return MicroDetailReport(not failures, metrics, tuple(failures), tuple(warnings))


def analyze_microdetail_regions(
    regions: Mapping[str, Any],
    *,
    min_dimension: int = 64,
    max_clipped_fraction: float = 0.08,
    tile_grid: int = 4,
) -> dict[str, MicroDetailReport]:
    """Analyze caller-provided crops, e.g. skin, hair, eyes, hands and materials."""
    if not regions:
        raise ValueError("at least one named image region is required")
    if any(not isinstance(name, str) or not name.strip() for name in regions):
        raise ValueError("region names must be non-empty strings")
    return {
        name: analyze_microdetail(
            crop, min_dimension=min_dimension,
            max_clipped_fraction=max_clipped_fraction, tile_grid=tile_grid,
        )
        for name, crop in regions.items()
    }


@dataclass(frozen=True)
class TextureBandSignature:
    """Signal-level texture fingerprint for a caller-identified semantic crop.

    Frequencies are image-signal measurements, not proof of semantic detail.
    The region label is supplied by a trusted cropper/detector; this function
    never claims to recognize skin, hair, fabric, eyes or nails by itself.
    """
    region_kind: str
    low_frequency_energy: float
    mid_frequency_energy: float
    high_frequency_energy: float
    high_frequency_share: float
    directional_coherence: float


def analyze_texture_signature(
    image_rgb: Any,
    *,
    region_kind: str,
) -> TextureBandSignature:
    """Measure frequency bands and directional structure in one semantic crop.

    Useful for tracking whether skin/hair/fabric crops retain their own
    high-frequency structure across generation and refinement. Compare like
    crop types at similar resolution; do not use as a standalone realism score.
    """
    allowed = {"skin", "hair", "fabric", "eye", "nail", "leather", "metal", "generic"}
    if not isinstance(region_kind, str) or region_kind not in allowed:
        raise ValueError(f"region_kind must be one of {sorted(allowed)}")
    rgb = _to_float_rgb(image_rgb)
    import numpy as np

    gray = rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722
    # Remove DC brightness and use a Hann window to reduce crop-boundary leakage.
    centered = gray - float(np.mean(gray))
    wy = np.hanning(gray.shape[0]) if gray.shape[0] > 2 else np.ones(gray.shape[0])
    wx = np.hanning(gray.shape[1]) if gray.shape[1] > 2 else np.ones(gray.shape[1])
    spectrum = np.fft.fftshift(np.fft.fft2(centered * wy[:, None] * wx[None, :]))
    power = np.abs(spectrum) ** 2
    height, width = gray.shape
    fy = np.fft.fftshift(np.fft.fftfreq(height))
    fx = np.fft.fftshift(np.fft.fftfreq(width))
    yy, xx = np.meshgrid(fy, fx, indexing="ij")
    radius = np.sqrt(xx * xx + yy * yy)
    # Radial Nyquist-normalized bands: broad structure, texture, fine detail.
    low = radius < 0.08
    mid = (radius >= 0.08) & (radius < 0.25)
    high = radius >= 0.25
    energies = [float(np.sum(power[mask])) for mask in (low, mid, high)]
    total = sum(energies)
    if total <= 1e-20:
        shares = (0.0, 0.0, 0.0)
    else:
        shares = tuple(value / total for value in energies)

    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)
    # Structure tensor: coherence approaches 1 for strongly directional
    # textures (e.g. aligned strands/weave) and 0 for isotropic structure.
    jxx = float(np.mean(gx * gx)) if gx.size else 0.0
    jyy = float(np.mean(gy * gy)) if gy.size else 0.0
    common_h = min(gx.shape[0], gy.shape[0])
    common_w = min(gx.shape[1], gy.shape[1])
    jxy = float(np.mean(gx[:common_h, :common_w] * gy[:common_h, :common_w])) if common_h and common_w else 0.0
    trace = jxx + jyy
    discriminant = max(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy) ** 0.5
    coherence = discriminant / max(trace, 1e-12)
    return TextureBandSignature(
        region_kind=region_kind,
        low_frequency_energy=shares[0],
        mid_frequency_energy=shares[1],
        high_frequency_energy=shares[2],
        high_frequency_share=shares[2],
        directional_coherence=float(min(1.0, max(0.0, coherence))),
    )


def compare_texture_signatures(
    reference: TextureBandSignature,
    candidate: TextureBandSignature,
) -> dict[str, float]:
    """Return bounded signal-level deviations for matched semantic crop types."""
    if reference.region_kind != candidate.region_kind:
        raise ValueError("texture signatures must use the same region_kind")
    fields = (
        "low_frequency_energy", "mid_frequency_energy",
        "high_frequency_energy", "directional_coherence",
    )
    return {
        name: abs(getattr(reference, name) - getattr(candidate, name))
        for name in fields
    }
