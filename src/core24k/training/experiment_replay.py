"""Deterministic replay of a previously recorded controlled experiment.

Replay re-evaluates the exact baseline and candidate configurations against the
same immutable benchmark and evaluator protocol. It does not train, promote, or
mutate the live model.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Mapping, Any

from .causal_memory import (
    LearningInterventionRecord,
    intervention_event_fingerprint,
    intervention_fingerprint,
)
from .promotion import PromotionResult


@dataclass(frozen=True)
class ExperimentReplayReport:
    replayed: bool
    exact_match: bool
    baseline_match: bool
    candidate_match: bool
    action_accuracy_delta_error: float | None
    value_mae_delta_error: float | None
    reason: str


def _digest(value: str, name: str) -> None:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{name} must be a SHA-256 digest")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ValueError(f"{name} must be a SHA-256 digest") from exc


def replay_controlled_experiment(
    record: LearningInterventionRecord,
    *,
    benchmark_sha256: str,
    protocol_sha256: str,
    evaluator: Callable[[Mapping[str, Any], str, str], PromotionResult],
    tolerance: float = 1e-9,
) -> ExperimentReplayReport:
    """Replay both recorded configurations and compare their measured result.

    evaluator(parameters, benchmark_sha256, protocol_sha256) must evaluate
    without updating the live model. The evaluator is called once for the
    baseline and once for the candidate, using identical benchmark/protocol IDs.
    """
    if not isinstance(record, LearningInterventionRecord):
        raise TypeError("record must be a LearningInterventionRecord")
    _digest(benchmark_sha256, "benchmark_sha256")
    _digest(protocol_sha256, "protocol_sha256")
    if benchmark_sha256 != record.benchmark_sha256:
        raise ValueError("replay benchmark differs from the recorded immutable benchmark")
    if protocol_sha256 != record.protocol_sha256:
        raise ValueError("replay evaluator protocol differs from the recorded protocol")
    if not record.baseline_parameters:
        raise ValueError("record has no baseline configuration and cannot be replayed")
    if intervention_fingerprint(record.intervention_parameters) != record.intervention_sha256:
        raise ValueError("recorded intervention configuration fingerprint is invalid")
    _digest(record.event_sha256, "record.event_sha256")
    _digest(record.previous_event_sha256, "record.previous_event_sha256")
    if intervention_event_fingerprint(record, record.previous_event_sha256) != record.event_sha256:
        raise ValueError("record integrity check failed; refusing replay")
    if not callable(evaluator):
        raise TypeError("evaluator must be callable")
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and non-negative")

    baseline = evaluator(record.baseline_parameters, benchmark_sha256, protocol_sha256)
    candidate = evaluator(record.intervention_parameters, benchmark_sha256, protocol_sha256)
    if not isinstance(baseline, PromotionResult) or not isinstance(candidate, PromotionResult):
        raise TypeError("evaluator must return PromotionResult for each configuration")
    if baseline.baseline.examples <= 0 or candidate.baseline.examples != baseline.baseline.examples:
        raise ValueError("replay evaluator did not use the same non-empty benchmark")
    if baseline.baseline_sha256 != baseline.candidate_sha256:
        raise ValueError("baseline replay must evaluate the baseline configuration against itself")
    if candidate.baseline_sha256 != candidate.candidate_sha256:
        raise ValueError("candidate replay must evaluate the candidate configuration against itself")

    baseline_match = baseline.candidate_sha256 == record.baseline_sha256
    candidate_match = candidate.candidate_sha256 == record.candidate_sha256
    action_error = None
    mae_error = None
    if record.action_accuracy_delta is not None:
        replay_delta = candidate.candidate.action_accuracy - baseline.candidate.action_accuracy
        action_error = abs(float(replay_delta) - record.action_accuracy_delta)
    if record.value_mae_delta is not None:
        replay_delta = candidate.candidate.value_mae - baseline.candidate.value_mae
        mae_error = abs(float(replay_delta) - record.value_mae_delta)
    metrics_match = (
        (action_error is None or action_error <= tolerance)
        and (mae_error is None or mae_error <= tolerance)
    )
    exact = baseline_match and candidate_match and metrics_match
    return ExperimentReplayReport(
        True, exact, baseline_match, candidate_match, action_error, mae_error,
        "Replay reproduced recorded checkpoints and metrics."
        if exact else
        "Replay completed, but checkpoint fingerprints or measured metrics differ from the record.",
    )
