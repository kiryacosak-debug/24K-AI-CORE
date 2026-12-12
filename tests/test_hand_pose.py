import pytest

from core24k.pose.hand import evaluate_hand_pose, extract_wholebody_hand


def hand():
    # 21 COCO hand points: wrist, then thumb/index/middle/ring/pinky chains.
    return [
        (.50,.80),(.42,.75),(.38,.68),(.34,.62),(.30,.56),
        (.43,.60),(.42,.48),(.41,.37),(.40,.27),
        (.50,.58),(.50,.45),(.50,.32),(.50,.19),
        (.57,.60),(.59,.48),(.61,.37),(.63,.28),
        (.64,.64),(.68,.55),(.71,.47),(.74,.40),
    ]


def with_confidence(points, confidence=.99):
    return [(x,y,confidence) for x,y in points]


def test_identical_hand_passes():
    report = evaluate_hand_pose(with_confidence(hand()), with_confidence(hand()))
    assert report.accepted
    assert report.mean_joint_error == pytest.approx(0.0)
    assert report.max_segment_relative_error == pytest.approx(0.0)


def test_hand_translation_scale_and_rotation_are_normalized():
    original = hand()
    # Rotate 90 degrees, scale and translate while keeping all points in frame.
    transformed = [(.15 + (.80-y)*.8, .15 + (x-.30)*.8) for x,y in original]
    report = evaluate_hand_pose(with_confidence(original), with_confidence(transformed))
    assert report.accepted
    assert report.mean_joint_error == pytest.approx(0.0, abs=1e-5)


def test_finger_pose_change_is_detected():
    changed = hand()
    changed[8] = (.22, .20)
    report = evaluate_hand_pose(with_confidence(hand()), with_confidence(changed))
    assert not report.accepted
    assert (
        "hand pose deviates from reference" in report.hard_failures
        or "finger segment geometry deviates from reference" in report.hard_failures
    )


def test_low_visibility_fails_closed():
    candidate = with_confidence(hand())
    for index in (8, *range(10, 21)):
        candidate[index] = (*candidate[index][:2], .1)
    report = evaluate_hand_pose(with_confidence(hand()), candidate)
    assert not report.accepted
    assert "insufficient visible hand joints" in report.hard_failures


def test_wholebody_hand_extraction_uses_coco_indices():
    points = [(0.5, 0.5, .9)] * 133
    points[91] = (.1,.2,.9)
    points[112] = (.8,.7,.9)
    assert extract_wholebody_hand(points, "left")[0] == (.1,.2,.9)
    assert extract_wholebody_hand(points, "right")[0] == (.8,.7,.9)
    with pytest.raises(ValueError):
        extract_wholebody_hand(points[:132], "left")
