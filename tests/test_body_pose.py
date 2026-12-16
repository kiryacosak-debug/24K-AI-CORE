import pytest

from core24k.evaluation.body_pose import (
    body_geometry_signature,
    evaluate_body_pose,
)


def pose(scale=1.0, shift=(0.0, 0.0), confidence=0.99):
    # Synthetic normalized COCO-17 skeleton, deliberately simple and symmetric.
    raw = [
        (.50,.08),(.48,.07),(.52,.07),(.46,.08),(.54,.08),
        (.40,.25),(.60,.25),(.34,.42),(.66,.42),(.30,.58),(.70,.58),
        (.44,.55),(.56,.55),(.43,.74),(.57,.74),(.42,.94),(.58,.94),
    ]
    return [
        (x*scale+shift[0], y*scale+shift[1], confidence)
        for x,y in raw
    ]


def test_identical_pose_and_geometry_pass():
    report = evaluate_body_pose(pose(), pose())
    assert report.accepted
    assert report.pose_similarity == pytest.approx(1.0)
    assert report.geometry_similarity == pytest.approx(1.0)


def test_translation_and_uniform_scale_are_normalized_out():
    report = evaluate_body_pose(pose(), pose(.8, (.05, .1)))
    assert report.accepted
    assert report.mean_joint_error == pytest.approx(0.0, abs=1e-6)


def test_pose_change_is_detected():
    changed = pose()
    changed[9] = (.12, .72, .99)
    report = evaluate_body_pose(pose(), changed, max_mean_joint_error=0.03)
    assert not report.accepted
    assert "pose geometry deviates from reference" in report.hard_failures


def test_body_ratio_change_is_detected():
    changed = pose()
    changed[5] = (.30, .25, .99)
    changed[6] = (.70, .25, .99)
    report = evaluate_body_pose(pose(), changed)
    assert not report.accepted
    assert "apparent body proportions deviate from reference" in report.hard_failures


def test_low_confidence_required_joints_fail_closed():
    changed = pose()
    changed[5] = (*changed[5][:2], .1)
    with pytest.raises(ValueError, match="required joints"):
        body_geometry_signature(changed)


def test_accepts_wholebody_133_using_body_prefix():
    points = pose() + [(0.5, 0.5, .9)] * 116
    assert len(points) == 133
    assert evaluate_body_pose(points, points).accepted


def test_rejects_bad_keypoints_and_thresholds():
    bad = pose()
    bad[0] = (float("nan"), 0.2, 0.9)
    with pytest.raises(ValueError):
        evaluate_body_pose(pose(), bad)
    with pytest.raises(ValueError):
        evaluate_body_pose(pose(), pose(), max_mean_joint_error=2.0)
