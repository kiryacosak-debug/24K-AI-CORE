from datetime import datetime, timezone

import pytest

from core24k.cognition.cycle import CognitiveCycle
from core24k.data.cognitive_experiences import CognitiveExperienceCorpus, CognitiveTrainingExample

NOW = datetime(2026, 12, 12, 12, tzinfo=timezone.utc)


def make_example(prediction_id, source="monitor", rights=True):
    return CognitiveTrainingExample(
        example_id=f"example-{prediction_id}",
        group_id=f"feedback:{prediction_id}",
        text="The system observed a verified outcome.",
        action_id="observe",
        value_target=0.75,
        source=source,
        license_id="license:owned",
        rights_verified=rights,
    )


def test_only_verified_feedback_with_provenance_enters_training_corpus():
    cycle = CognitiveCycle()
    corpus = CognitiveExperienceCorpus()
    cycle.record_action_feedback(
        "planner-v1", prediction_id="p1", outcome_id="o1",
        expected_outcome="done", observed_outcome="done",
        created_at=NOW, observed_at=NOW, source="monitor",
        verified=True, provenance="signed-observation-1",
    )
    accepted = cycle.ingest_verified_training_feedback(
        corpus, prediction_id="p1", example=make_example("p1")
    )
    assert accepted.example_id == "example-p1"
    assert corpus.examples() == (accepted,)


def test_unverified_feedback_cannot_enter_training_corpus():
    cycle = CognitiveCycle()
    corpus = CognitiveExperienceCorpus()
    cycle.record_action_feedback(
        "planner-v1", prediction_id="p2", outcome_id="o2",
        expected_outcome="done", observed_outcome="done",
        created_at=NOW, observed_at=NOW, source="monitor", verified=False,
    )
    with pytest.raises(PermissionError, match="verified feedback"):
        cycle.ingest_verified_training_feedback(
            corpus, prediction_id="p2", example=make_example("p2")
        )
    assert corpus.examples() == ()


def test_feedback_ingestion_rejects_source_or_group_mismatch():
    cycle = CognitiveCycle()
    corpus = CognitiveExperienceCorpus()
    cycle.record_action_feedback(
        "planner-v1", prediction_id="p3", outcome_id="o3",
        expected_outcome="done", observed_outcome="done",
        created_at=NOW, observed_at=NOW, source="monitor",
        verified=True, provenance="signed-observation-3",
    )
    with pytest.raises(ValueError, match="source"):
        cycle.ingest_verified_training_feedback(
            corpus, prediction_id="p3", example=make_example("p3",source="other")
        )
    wrong_group = CognitiveTrainingExample(
        example_id="wrong", group_id="unrelated-group",
        text="Another verified text sample.", action_id="observe",
        value_target=0.2, source="monitor", license_id="license:owned",
        rights_verified=True,
    )
    with pytest.raises(ValueError, match="group_id"):
        cycle.ingest_verified_training_feedback(
            corpus, prediction_id="p3", example=wrong_group
        )
    assert corpus.examples() == ()


def test_feedback_without_verified_usage_rights_is_rejected():
    cycle = CognitiveCycle()
    corpus = CognitiveExperienceCorpus()
    cycle.record_action_feedback(
        "planner-v1", prediction_id="p4", outcome_id="o4",
        expected_outcome="done", observed_outcome="done",
        created_at=NOW, observed_at=NOW, source="monitor",
        verified=True, provenance="signed-observation-4",
    )
    with pytest.raises(PermissionError, match="usage rights"):
        cycle.ingest_verified_training_feedback(
            corpus, prediction_id="p4", example=make_example("p4",rights=False)
        )
