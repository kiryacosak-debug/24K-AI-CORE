"""Fail-closed promotion gate for corrected native-model candidates."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping
import math


class CandidateStatus(str, Enum):
    ELIGIBLE = "eligible"
    REJECTED = "rejected"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


@dataclass(frozen=True)
class RevisionGatePolicy:
    """Minimum correction gain and maximum tolerated retention regression."""

    minimum_correction_exact_match_gain: float = 0.0
    minimum_correction_token_accuracy_gain: float = 0.0
    maximum_retention_exact_match_regression: float = 0.02
    maximum_retention_token_accuracy_regression: float = 0.02
    maximum_per_task_exact_match_regression: float = 0.05
    maximum_per_task_token_accuracy_regression: float = 0.05

    def __post_init__(self) -> None:
        for name in (
            "minimum_correction_exact_match_gain",
            "minimum_correction_token_accuracy_gain",
            "maximum_retention_exact_match_regression",
            "maximum_retention_token_accuracy_regression",
            "maximum_per_task_exact_match_regression",
            "maximum_per_task_token_accuracy_regression",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite non-negative number")
            if not math.isfinite(float(value)) or value < 0:
                raise ValueError(f"{name} must be a finite non-negative number")


@dataclass(frozen=True)
class RevisionGateResult:
    status: CandidateStatus
    reasons: tuple[str, ...]
    correction_exact_match_delta: float | None
    correction_token_accuracy_delta: float | None
    retention_exact_match_delta: float | None
    retention_token_accuracy_delta: float | None
    evaluated_tasks: tuple[str, ...]


def _comparison(value: Any, label: str) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} comparison is missing")
    if value.get("split") != "test":
        raise ValueError(f"{label} comparison must use the held-out test split")
    cases = value.get("cases_compared")
    if type(cases) is not int or cases < 1:
        raise ValueError(f"{label} comparison has no evaluated test cases")
    delta = value.get("delta")
    tasks = value.get("by_task_delta")
    if not isinstance(delta, Mapping) or not isinstance(tasks, Mapping) or not tasks:
        raise ValueError(f"{label} comparison lacks overall or per-task deltas")
    return delta, tasks


def _number(mapping: Mapping[str, Any], key: str, label: str) -> float:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} is missing numeric {key}")
    if not math.isfinite(float(value)):
        raise ValueError(f"{label} has non-finite {key}")
    return float(value)


def evaluate_revision_candidate(
    experiment: Any,
    *,
    policy: RevisionGatePolicy | None = None,
) -> RevisionGateResult:
    """Check correction gain and retention non-regression; never deploys weights.

    A candidate is eligible only with both independent held-out test suites.
    This result is evidence for a later explicit promotion decision, not an
    automatic update to the active model or to a revision ledger.
    """
    policy = policy or RevisionGatePolicy()
    if not isinstance(policy, RevisionGatePolicy):
        raise TypeError("policy must be a RevisionGatePolicy")
    correction = getattr(experiment, "benchmark_comparison", None)
    retention = getattr(experiment, "retention_comparison", None)
    if retention is None:
        return RevisionGateResult(
            CandidateStatus.INSUFFICIENT_EVIDENCE,
            ("A separate held-out retention test is required.",),
            None, None, None, None, (),
        )
    try:
        correction_delta, correction_tasks = _comparison(correction, "correction")
        retention_delta, retention_tasks = _comparison(retention, "retention")
        corr_exact = _number(correction_delta, "exact_match_rate", "correction")
        corr_token = _number(correction_delta, "mean_token_accuracy", "correction")
        ret_exact = _number(retention_delta, "exact_match_rate", "retention")
        ret_token = _number(retention_delta, "mean_token_accuracy", "retention")
        task_names = tuple(sorted(set(correction_tasks) | set(retention_tasks)))
        if not task_names:
            raise ValueError("no per-task evaluation results")
        failures: list[str] = []
        # Both correction metrics must meet their configured minimum. A gain in
        # one metric cannot conceal a flat or negative result in the other.
        if (
            corr_exact < policy.minimum_correction_exact_match_gain
            or corr_token < policy.minimum_correction_token_accuracy_gain
        ):
            failures.append("Correction benchmark did not meet both minimum gain thresholds.")
        if ret_exact < -policy.maximum_retention_exact_match_regression:
            failures.append("Retention exact-match regression exceeds policy.")
        if ret_token < -policy.maximum_retention_token_accuracy_regression:
            failures.append("Retention token-accuracy regression exceeds policy.")
        for task in task_names:
            for label, tasks, metric, limit in (
                ("correction", correction_tasks, "exact_match_rate_delta",
                 policy.maximum_per_task_exact_match_regression),
                ("correction", correction_tasks, "mean_token_accuracy_delta",
                 policy.maximum_per_task_token_accuracy_regression),
                ("retention", retention_tasks, "exact_match_rate_delta",
                 policy.maximum_per_task_exact_match_regression),
                ("retention", retention_tasks, "mean_token_accuracy_delta",
                 policy.maximum_per_task_token_accuracy_regression),
            ):
                if task not in tasks:
                    continue
                value = _number(tasks[task], metric, f"{label} task {task}")
                if value < -limit:
                    failures.append(f"{label} task '{task}' regressed on {metric} beyond policy.")
        return RevisionGateResult(
            CandidateStatus.REJECTED if failures else CandidateStatus.ELIGIBLE,
            tuple(failures) if failures else ("Correction gain and retention safeguards passed.",),
            corr_exact, corr_token, ret_exact, ret_token, task_names,
        )
    except (TypeError, ValueError) as exc:
        return RevisionGateResult(
            CandidateStatus.INSUFFICIENT_EVIDENCE, (str(exc),),
            None, None, None, None, (),
        )
