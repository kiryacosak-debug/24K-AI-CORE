from datetime import datetime, timezone

import pytest

from core24k.memory.cognitive import CognitiveMemory
from core24k.memory.episodic import Episode
from core24k.cognition.decision import ExperienceDecisionCandidate, ExperienceDecisionEngine


def test_forecast_is_scoped_and_calibrated_only_after_verified_resolution():
    memory = CognitiveMemory()
    memory.record_decision_forecast(
        forecast_id="f-1",
        context_ref="tenant-a:model",
        candidate_id="option-a",
        probabilities=(("success", 0.8), ("failure", 0.2)),
    )
    pending = memory.forecast_calibration(context_ref="tenant-a:model")
    assert pending.pending_count == 1
    assert pending.resolved_count == 0
    assert memory.forecast_calibration(context_ref="tenant-b:model").pending_count == 0

    resolved = memory.resolve_decision_forecast(
        forecast_id="f-1",
        context_ref="tenant-a:model",
        observed_outcome="success",
    )
    assert resolved.brier_score == pytest.approx(0.08)
    summary = memory.forecast_calibration(context_ref="tenant-a:model")
    assert summary.resolved_count == 1
    assert summary.pending_count == 0
    assert summary.mean_brier_score == pytest.approx(0.08)
    assert summary.per_outcome_counts == (("success", 1),)


def test_unexpected_verified_outcome_is_scored_as_surprise():
    memory = CognitiveMemory()
    memory.record_decision_forecast(
        forecast_id="f-2",
        context_ref="tenant-a:model",
        candidate_id="option-a",
        probabilities=(("success", 1.0),),
    )
    resolved = memory.resolve_decision_forecast(
        forecast_id="f-2",
        context_ref="tenant-a:model",
        observed_outcome="unexpected",
    )
    assert resolved.brier_score == pytest.approx(2.0)
    assert resolved.observed_outcome == "unexpected"


def test_forecast_cannot_be_resolved_twice_or_cross_scope():
    memory = CognitiveMemory()
    memory.record_decision_forecast(
        forecast_id="f-3",
        context_ref="tenant-a:model",
        candidate_id="option-a",
        probabilities=(("success", 1.0),),
    )
    with pytest.raises(PermissionError):
        memory.resolve_decision_forecast(
            forecast_id="f-3",
            context_ref="tenant-b:model",
            observed_outcome="success",
        )
    memory.resolve_decision_forecast(
        forecast_id="f-3",
        context_ref="tenant-a:model",
        observed_outcome="success",
    )
    with pytest.raises(ValueError, match="already been resolved"):
        memory.resolve_decision_forecast(
            forecast_id="f-3",
            context_ref="tenant-a:model",
            observed_outcome="success",
        )


def test_candidate_calibration_uses_only_resolved_forecasts_in_exact_scope():
    memory = CognitiveMemory()
    for index in range(5):
        memory.record_decision_forecast(
            forecast_id=f"forecast-{index}",
            context_ref="tenant-a:model-a",
            candidate_id="continue",
            probabilities=(("success", 0.8), ("failure", 0.2)),
        )
        memory.resolve_decision_forecast(
            forecast_id=f"forecast-{index}",
            context_ref="tenant-a:model-a",
            observed_outcome="failure",
        )

    calibrated = memory.calibrate_decision_probabilities(
        context_ref="tenant-a:model-a",
        candidate_id="continue",
        probabilities=(("success", 0.8), ("failure", 0.2)),
        min_support=5,
    )
    assert calibrated == (("success", 0.0), ("failure", 1.0))
    assert memory.calibrate_decision_probabilities(
        context_ref="tenant-b:model-a",
        candidate_id="continue",
        probabilities=(("success", 0.8), ("failure", 0.2)),
        min_support=5,
    ) == (("success", 0.8), ("failure", 0.2))


def test_candidate_calibration_falls_back_when_history_is_too_small():
    memory = CognitiveMemory()
    memory.record_decision_forecast(
        forecast_id="one",
        context_ref="tenant-a:model-a",
        candidate_id="continue",
        probabilities=(("success", 0.8), ("failure", 0.2)),
    )
    memory.resolve_decision_forecast(
        forecast_id="one",
        context_ref="tenant-a:model-a",
        observed_outcome="failure",
    )
    probabilities = (("success", 0.8), ("failure", 0.2))
    assert memory.calibrate_decision_probabilities(
        context_ref="tenant-a:model-a", candidate_id="continue",
        probabilities=probabilities, min_support=5,
    ) == probabilities


def test_future_decision_policy_changes_when_verified_calibration_reveals_overconfidence():
    memory = CognitiveMemory()
    now = datetime(2026, 12, 13, tzinfo=timezone.utc)
    for index, outcome in enumerate(("success", "success", "success", "success", "failure")):
        memory.record_verified_episode(
            Episode(
                event_id=f"continue-{index}", occurred_at=now,
                event_type="execute", subject="project", actors=(),
                outcome=outcome, source="verified-test",
            ),
            context_ref="tenant-a:model-a",
        )
    for index in range(5):
        memory.record_verified_episode(
            Episode(
                event_id=f"wait-{index}", occurred_at=now,
                event_type="wait", subject="project", actors=(),
                outcome="steady", source="verified-test",
            ),
            context_ref="tenant-a:model-a",
        )

    for index in range(5):
        memory.record_decision_forecast(
            forecast_id=f"continue-forecast-{index}",
            context_ref="tenant-a:model-a", candidate_id="continue",
            probabilities=(("success", 0.8), ("failure", 0.2)),
        )
        memory.resolve_decision_forecast(
            forecast_id=f"continue-forecast-{index}",
            context_ref="tenant-a:model-a", observed_outcome="failure",
        )

    result = ExperienceDecisionEngine().decide(
        (
            ExperienceDecisionCandidate(
                "continue", "project", "execute",
                (("success", 10.0), ("failure", -10.0)),
            ),
            ExperienceDecisionCandidate(
                "wait", "project", "wait", (("steady", 0.0),),
            ),
        ),
        memory=memory, context_ref="tenant-a:model-a",
    )
    assert result.selected_candidate_id == "wait"
    continue_audit = next(item for item in result.candidates if item.candidate_id == "continue")
    assert continue_audit.outcome_probabilities == (("success", 0.0), ("failure", 1.0))
    assert continue_audit.reason == "scored_from_verified_history_and_calibration"
