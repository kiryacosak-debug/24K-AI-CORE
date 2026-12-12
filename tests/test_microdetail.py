import numpy as np
import pytest

from core24k.evaluation.microdetail import (
    analyze_microdetail,
    analyze_microdetail_regions,
)


def test_detailed_image_returns_finite_multiscale_metrics():
    y, x = np.mgrid[0:256, 0:256]
    pattern = ((x * 17 + y * 31) % 256).astype(np.uint8)
    image = np.stack((pattern, pattern, pattern), axis=-1)
    report = analyze_microdetail(image)
    assert report.accepted
    assert report.metrics.width == 256
    assert report.metrics.height == 256
    assert report.metrics.gradient_energy > 0
    assert report.metrics.laplacian_variance > 0
    assert report.metrics.analyzed_tiles == 16


def test_low_resolution_crop_fails_configured_detail_floor():
    image = np.full((48, 48, 3), 127, dtype=np.uint8)
    report = analyze_microdetail(image, min_dimension=64)
    assert not report.accepted
    assert "resolution" in report.hard_failures[0]


def test_flat_crop_warns_about_missing_high_frequency_detail():
    image = np.full((128, 128, 3), 127, dtype=np.uint8)
    report = analyze_microdetail(image, min_dimension=64)
    assert report.accepted
    assert any("high-frequency" in warning for warning in report.warnings)


def test_clipped_image_fails():
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    image[:, 64:] = 255
    report = analyze_microdetail(image, min_dimension=64, max_clipped_fraction=0.1)
    assert not report.accepted
    assert "clipped" in report.hard_failures[0]


def test_region_analysis_returns_separate_reports():
    image = np.full((96, 96, 3), 128, dtype=np.uint8)
    reports = analyze_microdetail_regions(
        {"skin_crop": image, "hair_crop": image}, min_dimension=64
    )
    assert set(reports) == {"skin_crop", "hair_crop"}
    assert reports["skin_crop"] is not reports["hair_crop"]


def test_invalid_image_and_parameters_fail_closed():
    with pytest.raises(ValueError):
        analyze_microdetail(np.zeros((10, 10), dtype=np.uint8))
    with pytest.raises(ValueError):
        analyze_microdetail(np.zeros((10, 10, 3), dtype=np.uint8), tile_grid=0)
    with pytest.raises(ValueError):
        analyze_microdetail(np.zeros((10, 10, 3), dtype=np.uint8), max_clipped_fraction=2)


def test_float_rgb_range_is_supported():
    image = np.random.default_rng(7).random((64, 64, 3), dtype=np.float32)
    report = analyze_microdetail(image, min_dimension=64)
    assert report.metrics.width == 64
