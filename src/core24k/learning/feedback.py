"""Append-only prediction/outcome feedback; no silent model or policy mutation."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum


class FeedbackStatus(str, Enum):
    PENDING = "pending"
    MATCH = "match"
    MISMATCH = "mismatch"
    UNVERIFIED = "unverified"


@dataclass(frozen=True)
class Prediction:
    prediction_id: str
    strategy_id: str
    expected_outcome: str
    created_at: datetime
    context_ref: str | None = None

    def __post_init__(self) -> None:
        for name in ("prediction_id", "strategy_id", "expected_outcome"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        _require_aware(self.created_at, "created_at")


@dataclass(frozen=True)
class PredictionOutcome:
    outcome_id: str
    prediction_id: str
    observed_outcome: str
    observed_at: datetime
    source: str
    verified: bool = False
    provenance: str | None = None

    def __post_init__(self) -> None:
        for name in ("outcome_id", "prediction_id", "observed_outcome", "source"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        _require_aware(self.observed_at, "observed_at")
        if self.verified and not (self.provenance and self.provenance.strip()):
            raise ValueError("verified outcomes require non-empty provenance")


@dataclass(frozen=True)
class FeedbackAssessment:
    prediction: Prediction
    outcome: PredictionOutcome | None
    status: FeedbackStatus


@dataclass(frozen=True)
class StrategyPerformance:
    strategy_id: str
    verified_count: int
    matches: int
    mismatches: int

    @property
    def accuracy(self) -> float | None:
        if self.verified_count == 0:
            return None
        return self.matches / self.verified_count


class LearningLedger:
    """Record predictions and observations, then expose verified error signals.

    The ledger never rewrites predictions, changes model weights, or updates a
    strategy automatically. Only outcomes explicitly marked verified contribute
    to performance statistics; unverified observations remain visible.
    """

    def __init__(self) -> None:
        self._predictions: dict[str, Prediction] = {}
        self._outcomes: dict[str, PredictionOutcome] = {}
        self._outcome_by_prediction: dict[str, str] = {}

    def record_prediction(self, prediction: Prediction) -> None:
        if prediction.prediction_id in self._predictions:
            raise ValueError(f"duplicate prediction_id: {prediction.prediction_id}")
        self._predictions[prediction.prediction_id] = prediction

    def record_outcome(self, outcome: PredictionOutcome) -> None:
        if outcome.outcome_id in self._outcomes:
            raise ValueError(f"duplicate outcome_id: {outcome.outcome_id}")
        prediction = self._predictions.get(outcome.prediction_id)
        if prediction is None:
            raise KeyError(f"unknown prediction_id: {outcome.prediction_id}")
        if outcome.prediction_id in self._outcome_by_prediction:
            raise ValueError("a prediction can have only one canonical outcome")
        if outcome.observed_at < prediction.created_at:
            raise ValueError("outcome cannot precede its prediction")
        self._outcomes[outcome.outcome_id] = outcome
        self._outcome_by_prediction[outcome.prediction_id] = outcome.outcome_id

    def assess(self, prediction_id: str) -> FeedbackAssessment:
        prediction = self._predictions.get(prediction_id)
        if prediction is None:
            raise KeyError(f"unknown prediction_id: {prediction_id}")
        outcome_id = self._outcome_by_prediction.get(prediction_id)
        if outcome_id is None:
            return FeedbackAssessment(prediction, None, FeedbackStatus.PENDING)
        outcome = self._outcomes[outcome_id]
        if not outcome.verified:
            status = FeedbackStatus.UNVERIFIED
        elif outcome.observed_outcome == prediction.expected_outcome:
            status = FeedbackStatus.MATCH
        else:
            status = FeedbackStatus.MISMATCH
        return FeedbackAssessment(prediction, outcome, status)

    def performance(self, strategy_id: str) -> StrategyPerformance:
        if not isinstance(strategy_id, str) or not strategy_id.strip():
            raise ValueError("strategy_id must be a non-empty string")
        matches = mismatches = 0
        for prediction in self._predictions.values():
            if prediction.strategy_id != strategy_id:
                continue
            status = self.assess(prediction.prediction_id).status
            if status is FeedbackStatus.MATCH:
                matches += 1
            elif status is FeedbackStatus.MISMATCH:
                mismatches += 1
        return StrategyPerformance(strategy_id, matches + mismatches, matches, mismatches)

    def predictions(self, strategy_id: str | None = None) -> tuple[Prediction, ...]:
        items = self._predictions.values()
        if strategy_id is not None:
            items = (item for item in items if item.strategy_id == strategy_id)
        return tuple(sorted(items, key=lambda item: (item.created_at, item.prediction_id)))

    def outcomes(self) -> tuple[PredictionOutcome, ...]:
        return tuple(sorted(
            self._outcomes.values(),
            key=lambda item: (item.observed_at, item.outcome_id),
        ))


def _require_aware(value: datetime, field: str) -> None:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
