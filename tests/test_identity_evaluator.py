import pytest

from core24k.identity.evaluator import (
    build_reference_template,
    cosine_similarity,
    evaluate_identity,
    evaluate_identity_sequence,
)


def test_cosine_similarity_is_scale_invariant():
    assert cosine_similarity([1, 0], [8, 0]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine_similarity([1, 0], [-1, 0]) == pytest.approx(-1.0)


def test_reference_template_combines_multiple_views():
    template = build_reference_template([[1, 0], [0.8, 0.2]])
    assert len(template) == 2
    assert template[0] > template[1]


def test_identity_evaluator_accepts_candidate_above_calibrated_threshold():
    report = evaluate_identity(
        [[1, 0], [0.98, 0.02]], [0.99, 0.01],
        min_similarity=0.95, face_quality=0.9, min_face_quality=0.5,
    )
    assert report.accepted
    assert report.similarity >= 0.95
    assert report.reference_count == 2


def test_identity_evaluator_fails_closed_on_low_quality_crop():
    report = evaluate_identity(
        [[1, 0]], [1, 0], min_similarity=0.5,
        face_quality=0.2, min_face_quality=0.6,
    )
    assert not report.accepted
    assert report.reason == "face quality below calibrated minimum"


def test_identity_sequence_returns_scores_in_frame_order():
    scores = evaluate_identity_sequence([[1, 0]], [[1, 0], [0, 1], [-1, 0]],
                                        min_similarity=0.7)
    assert scores == pytest.approx((1.0, 0.0, -1.0))


@pytest.mark.parametrize("refs,candidate", [
    ([], [1, 0]),
    ([[0, 0]], [1, 0]),
    ([[1, 0]], [0, 0]),
    ([[1, 0]], [1, 0, 0]),
    ([[1, 0], [1, 0, 0]], [1, 0]),
])
def test_invalid_embedding_contracts_are_rejected(refs, candidate):
    with pytest.raises(ValueError):
        evaluate_identity(refs, candidate, min_similarity=0.5, face_quality=1.0)


def test_thresholds_must_be_calibrated_range():
    with pytest.raises(ValueError):
        evaluate_identity([[1, 0]], [1, 0], min_similarity=1.2, face_quality=1.0)
