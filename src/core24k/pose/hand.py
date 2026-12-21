"""Reference-relative COCO-WholeBody hand pose and finger-structure evaluator."""
from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, exp, hypot, isfinite, sin
from typing import Sequence


Point = Sequence[float]
HandKeypoints = Sequence[Point]
WHOLEBODY_COUNT = 133
LEFT_HAND_START = 91
RIGHT_HAND_START = 112
HAND_POINTS = 21
FINGER_CHAINS = (
    (0, 1, 2, 3, 4),       # thumb
    (0, 5, 6, 7, 8),       # index
    (0, 9, 10, 11, 12),    # middle
    (0, 13, 14, 15, 16),   # ring
    (0, 17, 18, 19, 20),   # pinky
)


@dataclass(frozen=True)
class HandPoseReport:
    accepted: bool
    pose_similarity: float
    finger_structure_similarity: float
    mean_joint_error: float
    max_segment_relative_error: float
    visible_joint_fraction: float
    hard_failures: tuple[str, ...]
    warnings: tuple[str, ...]


def extract_wholebody_hand(
    wholebody_keypoints: Sequence[Point], side: str
) -> tuple[tuple[float, float, float], ...]:
    """Extract 21 COCO-WholeBody points for one hand from a 133-point person."""
    if len(wholebody_keypoints) != WHOLEBODY_COUNT:
        raise ValueError("expected exactly 133 COCO-WholeBody keypoints")
    if side not in ("left", "right"):
        raise ValueError("side must be 'left' or 'right'")
    start = LEFT_HAND_START if side == "left" else RIGHT_HAND_START
    return _validate(wholebody_keypoints[start:start + HAND_POINTS])


def _validate(points: HandKeypoints) -> tuple[tuple[float, float, float], ...]:
    if len(points) != HAND_POINTS:
        raise ValueError("a COCO-WholeBody hand must contain exactly 21 keypoints")
    result = []
    for point in points:
        if len(point) != 3:
            raise ValueError("each hand keypoint must be (x, y, confidence)")
        x, y, confidence = (float(value) for value in point)
        if not all(isfinite(value) for value in (x, y, confidence)):
            raise ValueError("hand keypoints must be finite")
        if not 0 <= x <= 1 or not 0 <= y <= 1:
            raise ValueError("hand coordinates must be normalized to [0,1]")
        if not 0 <= confidence <= 1:
            raise ValueError("hand confidence must be in [0,1]")
        result.append((x, y, confidence))
    return tuple(result)


def _local_coordinates(
    points: tuple[tuple[float, float, float], ...], threshold: float
) -> tuple[tuple[float, float] | None, ...]:
    # COCO hand root (0) -> middle-finger MCP (9) defines palm axis and scale.
    wrist, middle_mcp = points[0], points[9]
    if min(wrist[2], middle_mcp[2]) < threshold:
        raise ValueError("wrist and middle-finger MCP must be confidently visible")
    dx, dy = middle_mcp[0] - wrist[0], middle_mcp[1] - wrist[1]
    scale = hypot(dx, dy)
    if scale <= 1e-5:
        raise ValueError("hand palm scale is degenerate")
    # Local x is perpendicular to palm axis; local y follows the palm axis.
    basis_x = (dy / scale, -dx / scale)
    basis_y = (dx / scale, dy / scale)
    return tuple(
        (
            (((p[0] - wrist[0]) * basis_x[0] + (p[1] - wrist[1]) * basis_x[1]) / scale,
             ((p[0] - wrist[0]) * basis_y[0] + (p[1] - wrist[1]) * basis_y[1]) / scale)
            if p[2] >= threshold else None
        )
        for p in points
    )


def _segments(points: tuple[tuple[float, float, float], ...],
              threshold: float) -> tuple[float | None, ...]:
    palm = hypot(points[9][0] - points[0][0], points[9][1] - points[0][1])
    if palm <= 1e-5:
        raise ValueError("hand palm scale is degenerate")
    lengths = []
    for chain in FINGER_CHAINS:
        for first, second in zip(chain, chain[1:]):
            if min(points[first][2], points[second][2]) >= threshold:
                lengths.append(hypot(
                    points[first][0] - points[second][0],
                    points[first][1] - points[second][1],
                ) / palm)
            else:
                lengths.append(None)
    return tuple(lengths)


def evaluate_hand_pose(
    reference_keypoints: HandKeypoints,
    candidate_keypoints: HandKeypoints,
    *,
    confidence_threshold: float = 0.35,
    min_visible_joint_fraction: float = 0.80,
    max_mean_joint_error: float = 0.16,
    max_segment_relative_error: float = 0.45,
) -> HandPoseReport:
    """Compare local hand pose and normalized finger-segment structure."""
    for name, value in (
        ("confidence_threshold", confidence_threshold),
        ("min_visible_joint_fraction", min_visible_joint_fraction),
        ("max_mean_joint_error", max_mean_joint_error),
        ("max_segment_relative_error", max_segment_relative_error),
    ):
        if type(value) not in (int, float) or not isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be finite and in [0,1]")
    ref, cand = _validate(reference_keypoints), _validate(candidate_keypoints)
    ref_local = _local_coordinates(ref, confidence_threshold)
    cand_local = _local_coordinates(cand, confidence_threshold)
    paired = [(a, b) for a, b in zip(ref_local, cand_local)
              if a is not None and b is not None]
    visible_fraction = len(paired) / HAND_POINTS
    if len(paired) < 8:
        raise ValueError("at least eight shared confident hand joints are required")
    mean_error = sum(hypot(a[0] - b[0], a[1] - b[1]) for a, b in paired) / len(paired)
    pose_similarity = exp(-mean_error / 0.20)

    ref_segments = _segments(ref, confidence_threshold)
    cand_segments = _segments(cand, confidence_threshold)
    segment_errors = [
        abs(a - b) / max(abs(a), 1e-4)
        for a, b in zip(ref_segments, cand_segments)
        if a is not None and b is not None
    ]
    if not segment_errors:
        raise ValueError("no finger segments have sufficient confidence")
    max_segment_error = max(segment_errors)
    structure_similarity = exp(-sum(segment_errors) / len(segment_errors))

    failures = []
    warnings = []
    if visible_fraction < min_visible_joint_fraction:
        failures.append("insufficient visible hand joints")
    if mean_error > max_mean_joint_error:
        failures.append("hand pose deviates from reference")
    if max_segment_error > max_segment_relative_error:
        failures.append("finger segment geometry deviates from reference")
    if visible_fraction < 1.0:
        warnings.append("some hand joints are occluded or low-confidence")
    if max_segment_error > 0.20:
        warnings.append("finger geometry differs; check foreshortening and occlusion")
    return HandPoseReport(
        not failures, pose_similarity, structure_similarity, mean_error,
        max_segment_error, visible_fraction, tuple(failures), tuple(warnings),
    )
