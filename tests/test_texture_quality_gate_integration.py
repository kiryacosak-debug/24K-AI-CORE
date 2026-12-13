import numpy as np
import pytest

from core24k.evaluation.gates import hard_quality_gate
from core24k.evaluation.microdetail import analyze_texture_signature


def _signature(image, region="skin"):
    return analyze_texture_signature(image, region_kind=region)


def test_hard_quality_gate_rejects_texture_signature_drift():
    y, x = np.mgrid[0:96, 0:96]
    reference_image = np.stack([((x % 8) < 2)] * 3, axis=-1).astype(np.float32)
    candidate_image = np.random.default_rng(42).random((96, 96, 3), dtype=np.float32)
    result = hard_quality_gate(
        identity_score=0.95,
        anatomy_passed=True,
        prompt_score=0.9,
        texture_signature_pairs=(
            (_signature(reference_image, "hair"), _signature(candidate_image, "hair")),
        ),
        texture_deviation_ceiling=0.01,
    )
    assert not result.accepted
    assert "hair texture signature deviates from reference" in result.hard_failures


def test_hard_quality_gate_accepts_matching_texture_signature():
    image = np.random.default_rng(7).random((96, 96, 3), dtype=np.float32)
    signature = _signature(image, "fabric")
    result = hard_quality_gate(
        identity_score=0.95,
        anatomy_passed=True,
        prompt_score=0.9,
        texture_signature_pairs=((signature, signature),),
    )
    assert result.accepted


def test_hard_quality_gate_validates_texture_deviation_ceiling():
    with pytest.raises(ValueError, match="texture_deviation_ceiling"):
        hard_quality_gate(
            identity_score=0.95,
            anatomy_passed=True,
            prompt_score=0.9,
            texture_deviation_ceiling=1.5,
        )
