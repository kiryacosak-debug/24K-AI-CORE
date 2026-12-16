from datetime import datetime, timezone

from core24k.memory.cognitive import CognitiveMemory
from core24k.memory.episodic import Episode


def episode(event_id, outcome, event_type="completed", subject="CORE cycle"):
    return Episode(
        event_id=event_id,
        occurred_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
        event_type=event_type,
        subject=subject,
        actors=("CORE",),
        outcome=outcome,
        source="verified",
    )


def test_prediction_uses_verified_scoped_history_and_reports_uncertainty():
    memory = CognitiveMemory()
    for event_id, outcome in (("a", "passed"), ("b", "passed"), ("c", "failed")):
        memory.record_verified_episode(episode(event_id, outcome), context_ref="tenant:model")
    memory.record_verified_episode(episode("foreign", "passed"), context_ref="other:model")
    memory.record_episode(episode("unverified", "passed"))

    prediction = memory.predict_episode_outcome(
        context_ref="tenant:model", subject="CORE cycle",
        event_type="completed", min_support=3,
    )
    assert prediction.predicted_outcome == "passed"
    assert prediction.support_count == 3
    assert prediction.confidence == 2 / 3
    assert prediction.evidence_event_ids == ("a", "b", "c")


def test_prediction_withholds_conclusion_until_minimum_support():
    memory = CognitiveMemory()
    memory.record_verified_episode(episode("a", "passed"), context_ref="tenant:model")
    prediction = memory.predict_episode_outcome(
        context_ref="tenant:model", subject="CORE cycle",
        event_type="completed", min_support=3,
    )
    assert prediction.predicted_outcome is None
    assert prediction.confidence == 0.0
    assert prediction.support_count == 1


def test_new_verified_counterexample_updates_next_prediction():
    memory = CognitiveMemory()
    for event_id in ("a", "b", "c"):
        memory.record_verified_episode(episode(event_id, "passed"), context_ref="tenant:model")
    first = memory.predict_episode_outcome(
        context_ref="tenant:model", subject="CORE cycle", event_type="completed",
    )
    memory.record_verified_episode(episode("d", "failed"), context_ref="tenant:model")
    corrected = memory.predict_episode_outcome(
        context_ref="tenant:model", subject="CORE cycle", event_type="completed",
    )
    assert first.predicted_outcome == "passed" and first.confidence == 1.0
    assert corrected.predicted_outcome == "passed" and corrected.confidence == 0.75
    assert corrected.support_count == 4
