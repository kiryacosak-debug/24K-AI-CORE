import pytest

from core24k.identity.runtime import (
    FaceDetection,
    choose_face,
    parse_yunet_detections,
)


def row(x=10.0, confidence=0.99):
    return [x, 20, 40, 50, 20, 30, 40, 30, 30, 40, 22, 55, 38, 55, confidence]


def test_parse_yunet_detection_and_five_landmarks():
    detections = parse_yunet_detections([row()])
    assert len(detections) == 1
    assert detections[0].bbox == (10, 20, 40, 50)
    assert detections[0].landmarks[2] == (30, 40)
    assert detections[0].confidence == pytest.approx(.99)


def test_parse_yunet_filters_low_confidence():
    assert parse_yunet_detections([row(confidence=.4)], .8) == ()


def test_parse_yunet_rejects_malformed_and_non_finite_rows():
    with pytest.raises(ValueError):
        parse_yunet_detections([[1, 2, 3]])
    bad = row()
    bad[4] = float("nan")
    with pytest.raises(ValueError):
        parse_yunet_detections([bad])


def test_choose_face_requires_explicit_selection_when_ambiguous():
    faces = parse_yunet_detections([row(), row(x=80)])
    with pytest.raises(ValueError, match="multiple faces"):
        choose_face(faces)
    assert choose_face(faces, 1) == faces[1]


def test_choose_face_rejects_missing_or_invalid_index():
    with pytest.raises(ValueError):
        choose_face([])
    with pytest.raises(IndexError):
        choose_face(parse_yunet_detections([row()]), 2)
