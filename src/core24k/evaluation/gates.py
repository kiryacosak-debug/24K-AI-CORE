"""Hard quality gates are evaluated before Pareto ranking."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from .body_pose import BodyPoseReport
from .microdetail import (
    MicroDetailReport,
    TextureBandSignature,
    compare_texture_signatures,
)
from core24k.pose.hand import HandPoseReport


@dataclass(frozen=True)
class GateResult:
    accepted: bool
    hard_failures: tuple[str, ...]
    warnings: tuple[str, ...]


def hard_quality_gate(
    *,
    identity_score: float,
    anatomy_passed: bool,
    prompt_score: float,
    identity_floor: float = .72,
    prompt_floor: float = .45,
    body_pose: BodyPoseReport | None = None,
    hand_reports: tuple[HandPoseReport, ...] | None = None,
    microdetail_reports: tuple[MicroDetailReport, ...] | None = None,
    texture_signature_pairs: tuple[
        tuple[TextureBandSignature, TextureBandSignature], ...
    ] | None = None,
    texture_deviation_ceiling: float = .20,
) -> GateResult:
    """Combine identity, anatomy, pose, hand and detail checks.

    Texture pairs compare a generated semantic crop with its chosen reference
    crop. The ceiling applies to the largest frequency/coherence deviation.
    These are signal-level consistency checks, not semantic recognition or a
    guarantee of photorealism; crop selection and reference suitability remain
    the caller's responsibility.
    """
    if not 0 <= identity_score <= 1 or not 0 <= prompt_score <= 1:
        raise ValueError("scores must be in [0, 1]")
    if (
        isinstance(texture_deviation_ceiling, bool)
        or not isinstance(texture_deviation_ceiling, (int, float))
        or not isfinite(float(texture_deviation_ceiling))
        or not 0 <= texture_deviation_ceiling <= 1
    ):
        raise ValueError("texture_deviation_ceiling must be finite and in [0, 1]")
    if texture_signature_pairs is not None and not isinstance(texture_signature_pairs, tuple):
        raise TypeError("texture_signature_pairs must be a tuple of reference/candidate pairs")

    failures: list[str] = []
    warnings: list[str] = []
    if identity_score < identity_floor:
        failures.append("identity threshold not met")
    if not anatomy_passed:
        failures.append("anatomy validation failed")
    if body_pose is not None and not body_pose.accepted:
        failures.append("body pose validation failed")
    if hand_reports is not None and any(not report.accepted for report in hand_reports):
        failures.append("hand pose validation failed")
    if microdetail_reports is not None and any(not report.accepted for report in microdetail_reports):
        failures.append("micro-detail quality validation failed")

    for reference, candidate in texture_signature_pairs or ():
        deviations = compare_texture_signatures(reference, candidate)
        largest = max(deviations.values(), default=0.0)
        if largest > texture_deviation_ceiling:
            failures.append(
                f"{reference.region_kind} texture signature deviates from reference"
            )

    if prompt_score < prompt_floor:
        warnings.append("prompt alignment is below target")
    return GateResult(not failures, tuple(failures), tuple(warnings))
