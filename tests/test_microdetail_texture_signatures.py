import numpy as np
import pytest

from core24k.evaluation.microdetail import (
    analyze_texture_signature, compare_texture_signatures,
)


def test_texture_signature_tracks_frequency_bands_for_hair_and_fabric_crops():
    y, x = np.mgrid[0:128, 0:128]
    stripes = ((x % 8) < 2).astype(np.float32)
    image = np.stack((stripes, stripes, stripes), axis=-1)
    signature = analyze_texture_signature(image, region_kind="hair")
    assert signature.region_kind == "hair"
    assert 0.0 <= signature.low_frequency_energy <= 1.0
    assert 0.0 <= signature.mid_frequency_energy <= 1.0
    assert 0.0 <= signature.high_frequency_energy <= 1.0
    assert signature.directional_coherence > 0.5


def test_texture_signature_comparison_requires_same_semantic_crop_type():
    image = np.random.default_rng(12).random((96, 96, 3), dtype=np.float32)
    reference = analyze_texture_signature(image, region_kind="skin")
    candidate = analyze_texture_signature(image.copy(), region_kind="skin")
    differences = compare_texture_signatures(reference, candidate)
    assert all(value == pytest.approx(0.0) for value in differences.values())
    fabric = analyze_texture_signature(image, region_kind="fabric")
    with pytest.raises(ValueError, match="same region_kind"):
        compare_texture_signatures(reference, fabric)


def test_texture_signature_rejects_unknown_region_kind():
    with pytest.raises(ValueError, match="region_kind"):
        analyze_texture_signature(np.zeros((32, 32, 3)), region_kind="unknown")
