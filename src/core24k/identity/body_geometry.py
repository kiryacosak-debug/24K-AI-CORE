"""Canonical body-geometry profiles and drift evaluation.

Measurements are derived from externally supplied, normalized pose landmarks.
This module does not infer landmarks, alter bodies, or claim visual accuracy;
the configured pose extractor and tolerances must be validated for deployment.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt
from statistics import median
from typing import Mapping, Sequence


Point3 = tuple[float, float, float]
REQUIRED_LANDMARKS = (
    "left_shoulder", "right_shoulder", "left_hip", "right_hip",
    "neck", "pelvis", "left_knee", "right_knee", "left_ankle", "right_ankle",
)


def _point(value: Sequence[float], name: str) -> Point3:
    if len(value) != 3:
        raise ValueError(f"{name} must be an (x, y, confidence) triple")
    point = tuple(float(v) for v in value)
    if any(not isfinite(v) for v in point):
        raise ValueError(f"{name} coordinates must be finite")
    if not 0.0 <= point[2] <= 1.0:
        raise ValueError(f"{name} confidence must be in [0, 1]")
    return point  # type: ignore[return-value]


def _distance(a: Point3, b: Point3) -> float:
    return sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)


@dataclass(frozen=True)
class BodyGeometryMeasurement:
    ratios: Mapping[str, float]
    minimum_confidence: float


def measure_body_geometry(
    landmarks: Mapping[str, Sequence[float]], *, min_confidence: float = 0.35,
) -> BodyGeometryMeasurement:
    """Measure scale-invariant proportions from normalized 2D pose landmarks."""
    if not isfinite(min_confidence) or not 0.0 <= min_confidence <= 1.0:
        raise ValueError("min_confidence must be in [0, 1]")
    missing = set(REQUIRED_LANDMARKS) - set(landmarks)
    if missing:
        raise ValueError(f"missing required body landmarks: {sorted(missing)}")
    p = {name: _point(landmarks[name], name) for name in REQUIRED_LANDMARKS}
    minimum = min(value[2] for value in p.values())
    if minimum < min_confidence:
        raise ValueError("body landmark confidence is below the configured minimum")

    shoulder = _distance(p["left_shoulder"], p["right_shoulder"])
    hip = _distance(p["left_hip"], p["right_hip"])
    torso = _distance(p["neck"], p["pelvis"])
    left_leg = _distance(p["left_hip"], p["left_knee"]) + _distance(p["left_knee"], p["left_ankle"])
    right_leg = _distance(p["right_hip"], p["right_knee"]) + _distance(p["right_knee"], p["right_ankle"])
    leg = (left_leg + right_leg) / 2.0
    values = (shoulder, hip, torso, left_leg, right_leg, leg)
    if any(value <= 1e-6 for value in values):
        raise ValueError("degenerate body landmarks cannot define proportions")
    return BodyGeometryMeasurement(
        ratios={
            "shoulder_to_hip_width": shoulder / hip,
            "hip_to_shoulder_width": hip / shoulder,
            "torso_to_leg_length": torso / leg,
            "leg_length_symmetry": min(left_leg, right_leg) / max(left_leg, right_leg),
        },
        minimum_confidence=minimum,
    )


@dataclass(frozen=True)
class BodyGeometryProfile:
    character_id: str
    version: int
    ratios: Mapping[str, float]
    source_reference_ids: tuple[str, ...]

    def validate(self) -> None:
        if not self.character_id.strip() or self.version < 1:
            raise ValueError("a character ID and positive profile version are required")
        if not self.source_reference_ids:
            raise ValueError("body profile must cite at least one approved source reference")
        if set(self.ratios) != {
            "shoulder_to_hip_width", "hip_to_shoulder_width",
            "torso_to_leg_length", "leg_length_symmetry",
        }:
            raise ValueError("body profile ratio set is incomplete or unsupported")
        if any(not isfinite(float(v)) or float(v) <= 0 for v in self.ratios.values()):
            raise ValueError("body profile ratios must be finite and positive")


def build_body_geometry_profile(
    character_id: str, measurements: Sequence[BodyGeometryMeasurement], *,
    source_reference_ids: Sequence[str], version: int = 1,
) -> BodyGeometryProfile:
    """Create a robust median profile from approved reference measurements."""
    if not measurements:
        raise ValueError("at least one approved body measurement is required")
    keys = set(measurements[0].ratios)
    if any(set(item.ratios) != keys for item in measurements):
        raise ValueError("all measurements must contain the same ratio set")
    profile = BodyGeometryProfile(
        character_id=character_id,
        version=version,
        ratios={key: median(float(item.ratios[key]) for item in measurements) for key in keys},
        source_reference_ids=tuple(source_reference_ids),
    )
    profile.validate()
    return profile


@dataclass(frozen=True)
class BodyGeometryReport:
    accepted: bool
    score: float
    max_relative_delta: float
    ratio_deltas: Mapping[str, float]
    reason: str | None = None


def evaluate_body_geometry(
    profile: BodyGeometryProfile, measurement: BodyGeometryMeasurement, *,
    max_relative_delta: float = 0.18,
) -> BodyGeometryReport:
    """Compare measured proportions to a canonical profile using explicit tolerances."""
    profile.validate()
    if not isfinite(max_relative_delta) or not 0.0 < max_relative_delta <= 1.0:
        raise ValueError("max_relative_delta must be in (0, 1]")
    if set(measurement.ratios) != set(profile.ratios):
        raise ValueError("measurement and canonical profile ratio sets must match")
    deltas = {
        key: abs(float(measurement.ratios[key]) - float(reference)) / float(reference)
        for key, reference in profile.ratios.items()
    }
    maximum = max(deltas.values())
    score = max(0.0, 1.0 - sum(deltas.values()) / len(deltas))
    accepted = maximum <= max_relative_delta
    return BodyGeometryReport(
        accepted=accepted,
        score=score,
        max_relative_delta=maximum,
        ratio_deltas=deltas,
        reason=None if accepted else "canonical body geometry tolerance exceeded",
    )


def evaluate_body_geometry_sequence(
    profile: BodyGeometryProfile, measurements: Sequence[BodyGeometryMeasurement], *,
    max_relative_delta: float = 0.18,
) -> tuple[BodyGeometryReport, ...]:
    if not measurements:
        raise ValueError("at least one frame measurement is required")
    return tuple(
        evaluate_body_geometry(profile, item, max_relative_delta=max_relative_delta)
        for item in measurements
    )
