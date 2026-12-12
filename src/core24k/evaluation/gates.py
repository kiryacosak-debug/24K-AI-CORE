"""Hard quality gates are evaluated before Pareto ranking."""
from __future__ import annotations

from dataclasses import dataclass

from .body_pose import BodyPoseReport
from .microdetail import MicroDetailReport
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
) -> GateResult:
    if not 0 <= identity_score <= 1 or not 0 <= prompt_score <= 1:
        raise ValueError("scores must be in [0, 1]")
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
    if prompt_score < prompt_floor:
        warnings.append("prompt alignment is below target")
    return GateResult(not failures, tuple(failures), tuple(warnings))
