"""Matched, evidence-bounded causal analysis of controlled interventions.

This engine estimates within-benchmark intervention effects from recorded
baseline/candidate evaluations. It refuses multi-variable changes and keeps
results observational when sample size or uncertainty is insufficient.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

from .causal_memory import LearningInterventionRecord, intervention_fingerprint


@dataclass(frozen=True)
class CausalEffectEstimate:
    parameter: str
    tested_value: Any
    benchmark_sha256: str
    protocol_sha256: str
    matched_baseline_sha256: str
    samples: int
    mean_action_accuracy_delta: float | None
    action_accuracy_ci95: tuple[float, float] | None
    mean_value_mae_delta: float | None
    value_mae_ci95: tuple[float, float] | None
    conclusion: str
    source_event_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class CausalLearningReport:
    accepted_records: int
    rejected_records: int
    estimates: tuple[CausalEffectEstimate, ...]
    limitations: tuple[str, ...]


def _mean_interval(values: list[float]) -> tuple[float, tuple[float, float]] | None:
    if not values:
        return None
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, (float("-inf"), float("inf"))
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    margin = 1.96 * math.sqrt(variance / len(values))
    return mean, (mean - margin, mean + margin)


def _one_change(
    baseline: Mapping[str, Any], candidate: Mapping[str, Any],
) -> tuple[str, Any] | None:
    if not baseline or not candidate:
        return None
    keys = set(baseline) | set(candidate)
    changed = [key for key in keys if baseline.get(key) != candidate.get(key)]
    if len(changed) != 1:
        return None
    key = changed[0]
    return key, candidate.get(key)



@dataclass(frozen=True)
class CausalExperimentRecommendation:
    proposed_parameters: Mapping[str, Any] | None
    changed_parameter: str | None
    evidence: CausalEffectEstimate | None
    requires_human_approval: bool
    recommendation: str


def recommend_single_variable_change(
    current_parameters: Mapping[str, Any],
    report: CausalLearningReport,
    *,
    minimum_samples: int = 3,
) -> CausalExperimentRecommendation:
    """Turn validated causal estimates into a proposal, never an activation."""
    if not isinstance(current_parameters, Mapping) or not current_parameters:
        raise ValueError("current_parameters must be a non-empty mapping")
    if not isinstance(report, CausalLearningReport):
        raise TypeError("report must be a CausalLearningReport")
    if type(minimum_samples) is not int or minimum_samples < 2:
        raise ValueError("minimum_samples must be at least two")

    eligible = []
    for estimate in report.estimates:
        if estimate.samples < minimum_samples:
            continue
        if estimate.conclusion != "consistent_benefit_on_measured_metrics":
            continue
        # A positive action-accuracy interval or negative error interval is
        # required; an estimate without a usable interval cannot drive a proposal.
        action_gain = (
            estimate.action_accuracy_ci95 is not None
            and estimate.action_accuracy_ci95[0] > 0
        )
        mae_gain = (
            estimate.value_mae_ci95 is not None
            and estimate.value_mae_ci95[1] < 0
        )
        if not (action_gain or mae_gain):
            continue
        if estimate.parameter not in current_parameters:
            continue
        if current_parameters[estimate.parameter] == estimate.tested_value:
            continue
        eligible.append(estimate)

    if not eligible:
        return CausalExperimentRecommendation(
            None, None, None, True,
            "No sufficiently repeated, matched, single-variable benefit is established. Keep current parameters.",
        )

    eligible.sort(key=lambda item: (
        -item.samples,
        -(item.mean_action_accuracy_delta or 0.0),
        item.parameter,
        repr(item.tested_value),
    ))
    chosen = eligible[0]
    proposed = dict(current_parameters)
    proposed[chosen.parameter] = chosen.tested_value
    return CausalExperimentRecommendation(
        proposed_parameters=proposed,
        changed_parameter=chosen.parameter,
        evidence=chosen,
        requires_human_approval=True,
        recommendation=(
            "A controlled candidate experiment is justified by repeated matched evidence. "
            "Human approval and a fresh isolated benchmark evaluation are required; "
            "this recommendation does not change the active model."
        ),
    )


class CausalLearningEngine:
    """Analyze repeated single-variable interventions on matched evaluations.

    Estimates are grouped by benchmark, evaluator protocol, baseline checkpoint,
    baseline configuration, changed parameter and tested value. The engine does
    not claim causation from a raw correlation and never promotes a model.
    """

    def __init__(self, *, minimum_samples: int = 3) -> None:
        if type(minimum_samples) is not int or minimum_samples < 2:
            raise ValueError("minimum_samples must be an integer of at least two")
        self.minimum_samples = minimum_samples

    def analyze(
        self, records: tuple[LearningInterventionRecord, ...],
    ) -> CausalLearningReport:
        if not isinstance(records, tuple):
            raise TypeError("records must be a tuple of LearningInterventionRecord")
        groups: dict[tuple[Any, ...], dict[str, Any]] = {}
        accepted = rejected = 0
        for record in records:
            if not isinstance(record, LearningInterventionRecord):
                raise TypeError("all records must be LearningInterventionRecord instances")
            change = _one_change(record.baseline_parameters, record.intervention_parameters)
            if change is None or record.outcome not in {"improved", "regression", "stable"}:
                rejected += 1
                continue
            if record.action_accuracy_delta is None and record.value_mae_delta is None:
                rejected += 1
                continue
            parameter, value = change
            # Fingerprint baseline configuration to prevent unmatched comparisons.
            key = (
                record.benchmark_sha256, record.protocol_sha256,
                record.baseline_sha256,
                intervention_fingerprint(record.baseline_parameters),
                parameter, repr(value),
            )
            group = groups.setdefault(key, {
                "parameter": parameter, "value": value,
                "benchmark": record.benchmark_sha256,
                "protocol": record.protocol_sha256,
                "baseline": record.baseline_sha256,
                "action": [], "mae": [], "event_ids": [],
            })
            if record.action_accuracy_delta is not None:
                metric = float(record.action_accuracy_delta)
                if not math.isfinite(metric):
                    rejected += 1
                    continue
                group["action"].append(metric)
            if record.value_mae_delta is not None:
                metric = float(record.value_mae_delta)
                if not math.isfinite(metric):
                    rejected += 1
                    continue
                group["mae"].append(metric)
            group["event_ids"].append(record.event_id)
            accepted += 1

        estimates = []
        for key in sorted(groups, key=lambda item: tuple(str(part) for part in item)):
            group = groups[key]
            action = _mean_interval(group["action"])
            mae = _mean_interval(group["mae"])
            samples = max(len(group["action"]), len(group["mae"]))
            if samples < self.minimum_samples:
                conclusion = "insufficient_repeated_evidence"
            else:
                action_benefit = action is not None and action[1][0] > 0
                action_harm = action is not None and action[1][1] < 0
                mae_benefit = mae is not None and mae[1][1] < 0
                mae_harm = mae is not None and mae[1][0] > 0
                if (action_benefit or mae_benefit) and not (action_harm or mae_harm):
                    conclusion = "consistent_benefit_on_measured_metrics"
                elif (action_harm or mae_harm) and not (action_benefit or mae_benefit):
                    conclusion = "consistent_regression_on_measured_metrics"
                elif action is not None or mae is not None:
                    conclusion = "mixed_or_uncertain_effect"
                else:
                    conclusion = "no_usable_metric"
            estimates.append(CausalEffectEstimate(
                parameter=group["parameter"], tested_value=group["value"],
                benchmark_sha256=group["benchmark"], protocol_sha256=group["protocol"],
                matched_baseline_sha256=group["baseline"], samples=samples,
                mean_action_accuracy_delta=action[0] if action else None,
                action_accuracy_ci95=action[1] if action else None,
                mean_value_mae_delta=mae[0] if mae else None,
                value_mae_ci95=mae[1] if mae else None,
                conclusion=conclusion,
                source_event_ids=tuple(sorted(set(group["event_ids"]))),
            ))
        return CausalLearningReport(
            accepted_records=accepted, rejected_records=rejected,
            estimates=tuple(estimates),
            limitations=(
                "A confidence interval over repeated runs is not proof of causation.",
                "Only recorded single-variable changes with identical benchmark, protocol, baseline checkpoint and baseline configuration are compared.",
                "Unmeasured confounders and benchmark representativeness remain external validity risks.",
                "No model activation or automatic parameter change is performed.",
            ),
        )
