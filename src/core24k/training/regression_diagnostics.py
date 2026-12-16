"""Evidence-based diagnostics for capability regressions.

These rules identify plausible contributing factors; metric correlations do not
establish causal mechanisms. Missing telemetry is reported as missing, never
silently replaced with inferred counts.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping


@dataclass(frozen=True)
class DiagnosticThresholds:
    regression_delta: float = 0.05
    meaningful_improvement_delta: float = 0.05
    minimum_new_examples: int = 5
    minimum_replay_examples: int = 1
    train_validation_gap: float = 0.05

    def __post_init__(self) -> None:
        for name in ("regression_delta", "meaningful_improvement_delta", "train_validation_gap"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        for name in ("minimum_new_examples", "minimum_replay_examples"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")


@dataclass(frozen=True)
class RegressionDiagnosticInput:
    previous_action_accuracy: Mapping[str, float]
    current_action_accuracy: Mapping[str, float]
    new_examples_by_action: Mapping[str, int] | None = None
    replay_examples_by_action: Mapping[str, int] | None = None
    training_accuracy_delta: float | None = None
    validation_accuracy_delta: float | None = None
    training_loss_delta: float | None = None
    validation_loss_delta: float | None = None


@dataclass(frozen=True)
class DiagnosticFinding:
    cause: str
    confidence: str
    affected_actions: tuple[str, ...]
    evidence: tuple[str, ...]


@dataclass(frozen=True)
class RegressionDiagnosis:
    status: str
    action_accuracy_deltas: tuple[tuple[str, float], ...]
    findings: tuple[DiagnosticFinding, ...]
    limitations: tuple[str, ...]


def _scores(values: Mapping[str, float], label: str) -> dict[str, float]:
    if not isinstance(values, Mapping) or not values:
        raise ValueError(f"{label} must be a non-empty action-to-accuracy mapping")
    result: dict[str, float] = {}
    for action, raw in values.items():
        if not isinstance(action, str) or not action.strip():
            raise ValueError(f"{label} action names must be non-empty strings")
        score = float(raw)
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(f"{label} accuracies must be finite and between zero and one")
        result[action] = score
    return result


def _counts(values: Mapping[str, int] | None, label: str) -> dict[str, int] | None:
    if values is None:
        return None
    if not isinstance(values, Mapping):
        raise ValueError(f"{label} must be an action-to-count mapping")
    result: dict[str, int] = {}
    for action, count in values.items():
        if not isinstance(action, str) or not action.strip():
            raise ValueError(f"{label} action names must be non-empty strings")
        if type(count) is not int or count < 0:
            raise ValueError(f"{label} counts must be non-negative integers")
        result[action] = count
    return result


def diagnose_regression(
    data: RegressionDiagnosticInput,
    *,
    thresholds: DiagnosticThresholds = DiagnosticThresholds(),
) -> RegressionDiagnosis:
    """Return deterministic, evidence-labelled hypotheses for measured drops."""
    if not isinstance(data, RegressionDiagnosticInput):
        raise TypeError("data must be a RegressionDiagnosticInput")
    if not isinstance(thresholds, DiagnosticThresholds):
        raise TypeError("thresholds must be DiagnosticThresholds")

    previous = _scores(data.previous_action_accuracy, "previous_action_accuracy")
    current = _scores(data.current_action_accuracy, "current_action_accuracy")
    if previous.keys() != current.keys():
        raise ValueError("previous and current action coverage must match")
    new_counts = _counts(data.new_examples_by_action, "new_examples_by_action")
    replay_counts = _counts(data.replay_examples_by_action, "replay_examples_by_action")

    train_delta = data.training_accuracy_delta
    validation_delta = data.validation_accuracy_delta
    train_loss_delta = data.training_loss_delta
    validation_loss_delta = data.validation_loss_delta
    for name, value in (("training_accuracy_delta", train_delta),
                        ("validation_accuracy_delta", validation_delta),
                        ("training_loss_delta", train_loss_delta),
                        ("validation_loss_delta", validation_loss_delta)):
        if value is not None and not math.isfinite(value):
            raise ValueError(f"{name} must be finite when supplied")

    deltas = {action: current[action] - previous[action] for action in sorted(previous)}
    regressed = tuple(action for action, delta in deltas.items()
                      if delta < -thresholds.regression_delta)
    improved = tuple(action for action, delta in deltas.items()
                     if delta > thresholds.meaningful_improvement_delta)
    rows = tuple((action, deltas[action]) for action in sorted(deltas))
    if not regressed:
        return RegressionDiagnosis(
            "no_material_regression", rows, (),
            ("No action exceeded the configured regression threshold.",
             "This result covers only the supplied action metrics."),
        )

    findings: list[DiagnosticFinding] = []
    limitations: list[str] = [
        "Findings are evidence-based hypotheses, not proof of causal mechanisms.",
        "The diagnosis covers only supplied actions and telemetry.",
    ]

    if new_counts is not None:
        scarce = tuple(action for action in regressed
                       if new_counts.get(action, 0) < thresholds.minimum_new_examples)
        if scarce:
            findings.append(DiagnosticFinding(
                "data_scarcity", "medium", scarce,
                tuple(f"{action}: {new_counts.get(action, 0)} new verified examples; "
                      f"threshold is {thresholds.minimum_new_examples}."
                      for action in scarce),
            ))
    else:
        limitations.append("New-example counts were not supplied; data scarcity cannot be assessed.")

    if replay_counts is not None:
        weak_replay = tuple(action for action in regressed
                            if replay_counts.get(action, 0) < thresholds.minimum_replay_examples)
        if weak_replay:
            findings.append(DiagnosticFinding(
                "catastrophic_forgetting", "medium", weak_replay,
                tuple(f"{action}: {replay_counts.get(action, 0)} replay examples; "
                      f"minimum is {thresholds.minimum_replay_examples}."
                      for action in weak_replay),
            ))
    else:
        limitations.append("Replay counts were not supplied; forgetting due to insufficient replay cannot be assessed.")

    accuracy_overfit = (
        train_delta is not None and validation_delta is not None
        and train_delta > thresholds.train_validation_gap
        and validation_delta < -thresholds.regression_delta
    )
    loss_overfit = (
        train_loss_delta is not None and validation_loss_delta is not None
        and train_loss_delta < -thresholds.train_validation_gap
        and validation_loss_delta > thresholds.train_validation_gap
    )
    if accuracy_overfit or loss_overfit:
        evidence = []
        if accuracy_overfit:
            evidence.append(
                f"Training accuracy changed by {train_delta:.4f} while validation accuracy "
                f"changed by {validation_delta:.4f}."
            )
        if loss_overfit:
            evidence.append(
                f"Training loss changed by {train_loss_delta:.4f} while validation loss "
                f"changed by {validation_loss_delta:.4f}."
            )
        findings.append(DiagnosticFinding("overfitting", "medium", regressed, tuple(evidence)))
    elif ((train_delta is None or validation_delta is None)
          and (train_loss_delta is None or validation_loss_delta is None)):
        limitations.append(
            "Paired training/validation accuracy or loss deltas are required to assess overfitting."
        )

    if improved:
        findings.append(DiagnosticFinding(
            "knowledge_interference", "low", tuple(sorted(set(regressed) | set(improved))),
            ("Some actions regressed while other actions improved on the same supplied comparison; "
             "this trade-off is consistent with possible interference but does not prove it.",),
        ))

    if not findings:
        findings.append(DiagnosticFinding(
            "unclassified", "low", regressed,
            ("A regression is measured, but the supplied telemetry does not distinguish its cause.",),
        ))
    return RegressionDiagnosis("regression_detected", rows, tuple(findings), tuple(limitations))
