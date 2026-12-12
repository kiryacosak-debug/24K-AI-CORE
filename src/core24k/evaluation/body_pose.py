"""Reference-relative 2D body geometry and pose consistency evaluation.

Consumes COCO-17 body keypoints or the first 17 body points of a COCO-WholeBody
133-point observation. This is a screening signal, not 3D anthropometry or a
general-purpose anatomy detector. Perspective, clothing, occlusion and pose
change can alter apparent ratios; thresholds must be calibrated.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, hypot, isfinite
from typing import Sequence


Point = Sequence[float]
Keypoints = Sequence[Point]

# COCO-17: nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles.
NOSE, LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR = range(5)
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_ELBOW, RIGHT_ELBOW = 7, 8
LEFT_WRIST, RIGHT_WRIST = 9, 10
LEFT_HIP, RIGHT_HIP = 11, 12
LEFT_KNEE, RIGHT_KNEE = 13, 14
LEFT_ANKLE, RIGHT_ANKLE = 15, 16
COCO17_COUNT = 17


@dataclass(frozen=True)
class BodyGeometrySignature:
    shoulder_to_torso: float
    hip_to_torso: float
    upper_arm_to_torso: float
    lower_arm_to_torso: float
    upper_leg_to_torso: float
    lower_leg_to_torso: float


@dataclass(frozen=True)
class BodyPoseReport:
    accepted: bool
    pose_similarity: float
    geometry_similarity: float
    mean_joint_error: float
    geometry_max_relative_error: float
    visible_joint_fraction: float
    hard_failures: tuple[str, ...]
    warnings: tuple[str, ...]


def _validated(points: Keypoints) -> tuple[tuple[float, float, float], ...]:
    if len(points) not in (COCO17_COUNT, 133):
        raise ValueError("expected COCO-17 or COCO-WholeBody-133 keypoints")
    result = []
    for point in points[:COCO17_COUNT]:
        if len(point) != 3:
            raise ValueError("each keypoint must be (x, y, confidence)")
        x, y, confidence = (float(value) for value in point)
        if not all(isfinite(value) for value in (x, y, confidence)):
            raise ValueError("keypoint values must be finite")
        if not 0 <= x <= 1 or not 0 <= y <= 1:
            raise ValueError("keypoint coordinates must be normalized to [0,1]")
        if not 0 <= confidence <= 1:
            raise ValueError("keypoint confidence must be in [0,1]")
        result.append((x, y, confidence))
    return tuple(result)


def _distance(a: tuple[float, float, float],
              b: tuple[float, float, float]) -> float:
    return hypot(a[0] - b[0], a[1] - b[1])


def _require_visible(points: tuple[tuple[float, float, float], ...],
                     indices: Sequence[int], threshold: float) -> None:
    missing = [index for index in indices if points[index][2] < threshold]
    if missing:
        raise ValueError(f"insufficient keypoint confidence for required joints: {missing}")


def body_geometry_signature(
    keypoints: Keypoints, *, confidence_threshold: float = 0.35
) -> BodyGeometrySignature:
    """Extract six perspective-sensitive 2D ratios from COCO body joints."""
    if not isfinite(confidence_threshold) or not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be in [0,1]")
    p = _validated(keypoints)
    required = (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP,
                LEFT_ELBOW, RIGHT_ELBOW, LEFT_WRIST, RIGHT_WRIST,
                LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE)
    _require_visible(p, required, confidence_threshold)
    shoulder_mid = ((p[5][0] + p[6][0]) / 2, (p[5][1] + p[6][1]) / 2, 1)
    hip_mid = ((p[11][0] + p[12][0]) / 2, (p[11][1] + p[12][1]) / 2, 1)
    torso = _distance(shoulder_mid, hip_mid)
    if torso <= 1e-5:
        raise ValueError("torso scale is degenerate")
    shoulder_width = _distance(p[5], p[6])
    hip_width = _distance(p[11], p[12])
    upper_arm = (_distance(p[5], p[7]) + _distance(p[6], p[8])) / 2
    lower_arm = (_distance(p[7], p[9]) + _distance(p[8], p[10])) / 2
    upper_leg = (_distance(p[11], p[13]) + _distance(p[12], p[14])) / 2
    lower_leg = (_distance(p[13], p[15]) + _distance(p[14], p[16])) / 2
    return BodyGeometrySignature(
        shoulder_width / torso, hip_width / torso,
        upper_arm / torso, lower_arm / torso,
        upper_leg / torso, lower_leg / torso,
    )


def _normalized_pose(points: tuple[tuple[float, float, float], ...],
                     confidence_threshold: float) -> tuple[tuple[float, float] | None, ...]:
    visible = [p for p in points if p[2] >= confidence_threshold]
    if len(visible) < 6:
        raise ValueError("at least six confident body keypoints are required")
    center_x = sum(p[0] for p in visible) / len(visible)
    center_y = sum(p[1] for p in visible) / len(visible)
    scale = hypot(max(p[0] for p in visible) - min(p[0] for p in visible),
                  max(p[1] for p in visible) - min(p[1] for p in visible))
    if scale <= 1e-5:
        raise ValueError("pose scale is degenerate")
    return tuple(
        ((p[0] - center_x) / scale, (p[1] - center_y) / scale)
        if p[2] >= confidence_threshold else None
        for p in points
    )


def evaluate_body_pose(
    reference_keypoints: Keypoints,
    candidate_keypoints: Keypoints,
    *,
    confidence_threshold: float = 0.35,
    max_mean_joint_error: float = 0.12,
    max_geometry_relative_error: float = 0.30,
    min_visible_joint_fraction: float = 0.65,
) -> BodyPoseReport:
    """Compare pose shape and apparent body ratios against a reference image."""
    for name, value in (
        ("confidence_threshold", confidence_threshold),
        ("max_mean_joint_error", max_mean_joint_error),
        ("max_geometry_relative_error", max_geometry_relative_error),
        ("min_visible_joint_fraction", min_visible_joint_fraction),
    ):
        if not isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be finite and in [0,1]")
    ref = _validated(reference_keypoints)
    cand = _validated(candidate_keypoints)
    ref_norm = _normalized_pose(ref, confidence_threshold)
    cand_norm = _normalized_pose(cand, confidence_threshold)
    paired = [(a, b) for a, b in zip(ref_norm, cand_norm)
              if a is not None and b is not None]
    visible_fraction = len(paired) / COCO17_COUNT
    if len(paired) < 6:
        raise ValueError("reference and candidate need at least six shared confident joints")
    mean_error = sum(hypot(a[0] - b[0], a[1] - b[1]) for a, b in paired) / len(paired)
    pose_similarity = exp(-mean_error / 0.15)

    ref_geometry = body_geometry_signature(ref, confidence_threshold=confidence_threshold)
    cand_geometry = body_geometry_signature(cand, confidence_threshold=confidence_threshold)
    ref_values = tuple(ref_geometry.__dict__.values())
    cand_values = tuple(cand_geometry.__dict__.values())
    relative_errors = [abs(a - b) / max(abs(a), 1e-4)
                       for a, b in zip(ref_values, cand_values)]
    max_relative_error = max(relative_errors)
    geometry_similarity = exp(-sum(relative_errors) / len(relative_errors))

    failures = []
    warnings = []
    if visible_fraction < min_visible_joint_fraction:
        failures.append("insufficient shared visible body joints")
    if mean_error > max_mean_joint_error:
        failures.append("pose geometry deviates from reference")
    if max_relative_error > max_geometry_relative_error:
        failures.append("apparent body proportions deviate from reference")
    if visible_fraction < 0.85:
        warnings.append("some body joints are occluded or low-confidence")
    if max_relative_error > 0.15:
        warnings.append("2D body ratios may be affected by perspective or pose")
    return BodyPoseReport(
        not failures, pose_similarity, geometry_similarity, mean_error,
        max_relative_error, visible_fraction, tuple(failures), tuple(warnings),
    )
