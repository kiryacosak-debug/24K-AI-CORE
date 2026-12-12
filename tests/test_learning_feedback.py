from datetime import datetime, timedelta, timezone

import pytest

from core24k.learning.feedback import (
    FeedbackStatus,
    LearningLedger,
    Prediction,
    PredictionOutcome,
)

NOW = datetime(2026, 12, 12, 9, tzinfo=timezone.utc)


def prediction(identifier="p-1", strategy="planner-v1", expected="success"):
    return Prediction(identifier, strategy, expected, NOW, "context-1")


def outcome(identifier="o-1", prediction_id="p-1", observed="success", verified=True):
    return PredictionOutcome(
        identifier, prediction_id, observed, NOW + timedelta(minutes=1),
        "test-observer", verified, "signed-evaluation" if verified else None,
    )


def test_prediction_is_pending_until_observed():
    ledger = LearningLedger()
    ledger.record_prediction(prediction())
    assert ledger.assess("p-1").status is FeedbackStatus.PENDING


def test_verified_match_and_mismatch_feed_strategy_metrics():
    ledger = LearningLedger()
    ledger.record_prediction(prediction("p-1", expected="success"))
    ledger.record_prediction(prediction("p-2", expected="success"))
    ledger.record_outcome(outcome("o-1", "p-1", "success"))
    ledger.record_outcome(outcome("o-2", "p-2", "failure"))
    assert ledger.assess("p-1").status is FeedbackStatus.MATCH
    assert ledger.assess("p-2").status is FeedbackStatus.MISMATCH
    metrics = ledger.performance("planner-v1")
    assert (metrics.verified_count, metrics.matches, metrics.mismatches) == (2, 1, 1)
    assert metrics.accuracy == 0.5


def test_unverified_feedback_is_visible_but_excluded_from_metrics():
    ledger = LearningLedger()
    ledger.record_prediction(prediction())
    ledger.record_outcome(outcome(verified=False))
    assert ledger.assess("p-1").status is FeedbackStatus.UNVERIFIED
    assert ledger.performance("planner-v1").verified_count == 0
    assert ledger.performance("planner-v1").accuracy is None


def test_outcome_requires_existing_prediction_and_unique_canonical_outcome():
    ledger = LearningLedger()
    with pytest.raises(KeyError):
        ledger.record_outcome(outcome())
    ledger.record_prediction(prediction())
    ledger.record_outcome(outcome())
    with pytest.raises(ValueError, match="one canonical outcome"):
        ledger.record_outcome(outcome("o-2"))


def test_duplicate_ids_and_outcome_before_prediction_are_rejected():
    ledger = LearningLedger()
    ledger.record_prediction(prediction())
    with pytest.raises(ValueError, match="duplicate prediction_id"):
        ledger.record_prediction(prediction())
    early = PredictionOutcome(
        "o-early", "p-1", "success", NOW - timedelta(seconds=1), "source"
    )
    with pytest.raises(ValueError, match="cannot precede"):
        ledger.record_outcome(early)


def test_verified_outcome_requires_provenance_and_timestamps_must_be_aware():
    with pytest.raises(ValueError, match="provenance"):
        PredictionOutcome("o", "p", "success", NOW, "source", True)
    with pytest.raises(ValueError, match="timezone-aware"):
        Prediction("p", "s", "success", datetime(2026, 12, 12))


def test_prediction_history_is_ordered_and_preserved():
    ledger = LearningLedger()
    ledger.record_prediction(prediction("p-2"))
    ledger.record_prediction(Prediction("p-1", "other", "x", NOW))
    assert [item.prediction_id for item in ledger.predictions()] == ["p-1", "p-2"]
    assert len(ledger.predictions("planner-v1")) == 1


def test_strategy_performance_summarizes_only_verified_numeric_outcomes():
    ledger = LearningLedger()
    for index, (verified, reward) in enumerate(((True, 0.8), (True, -0.2), (False, 1.0))):
        prediction_id = f"numeric-performance-{index}"
        ledger.record_prediction(Prediction(prediction_id, "inspect", "success", NOW))
        ledger.record_outcome(PredictionOutcome(
            f"numeric-outcome-{index}", prediction_id, "success",
            NOW + timedelta(minutes=1), "verified-reward", verified,
            f"signed-{index}" if verified else None, observed_value=reward,
        ))
    performance = ledger.performance("inspect")
    assert performance.verified_count == 2
    assert performance.numeric_count == 2
    assert performance.mean_observed_value == pytest.approx(0.3)
