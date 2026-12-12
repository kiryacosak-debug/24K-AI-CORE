from datetime import datetime, timedelta, timezone

import pytest

from core24k.auth.session import PrincipalContext, TenantScope
from core24k.cognition.cycle import CognitiveCycle
from core24k.profiles.access import ProfilePrincipal
from core24k.data.persistent_experiences import SQLiteCognitiveExperienceStore

NOW = datetime(2026, 12, 12, 12, tzinfo=timezone.utc)


def context():
    return PrincipalContext(
        principal=ProfilePrincipal("tenant-feedback"),
        tenant=TenantScope("tenant-feedback"),
        issuer="https://issuer.example", audience="24k-tests",
        expires_at=2_000_000_000,
    )


def cycle_with_feedback(*, verified=True, observed_value=0.75):
    cycle = CognitiveCycle()
    cycle.record_action_feedback(
        "inspect", prediction_id="prediction-1", outcome_id="outcome-1",
        expected_outcome="safe", observed_outcome="safe",
        created_at=NOW, observed_at=NOW + timedelta(minutes=1),
        source="owned-evaluation", verified=verified,
        provenance="signed-evaluation" if verified else None,
        observed_value=observed_value,
    )
    return cycle


def test_verified_numeric_feedback_enters_tenant_scoped_native_training_corpus(tmp_path):
    cycle = cycle_with_feedback()
    store = SQLiteCognitiveExperienceStore(tmp_path / "feedback.sqlite3")
    example = cycle.persist_verified_action_feedback(
        store, context(), prediction_id="prediction-1",
        example_id="feedback-1", group_id="prediction-1",
        experience_text="Inspect the verified task state before choosing an action.",
        license_id="license:owned-evaluation", rights_verified=True,
    )
    assert example.action_id == "inspect"
    assert example.observed_action_outcome_value == 0.75
    loaded = store.load(context=context()).examples()
    assert loaded == (example,)


def test_unverified_feedback_cannot_become_a_training_label(tmp_path):
    cycle = cycle_with_feedback(verified=False)
    store = SQLiteCognitiveExperienceStore(tmp_path / "feedback.sqlite3")
    with pytest.raises(PermissionError, match="only verified feedback"):
        cycle.persist_verified_action_feedback(
            store, context(), prediction_id="prediction-1",
            example_id="feedback-2", group_id="prediction-1",
            experience_text="Unverified event.", license_id="license:owned",
            rights_verified=True,
        )
    assert store.count(context=context()) == 0


def test_feedback_requires_numeric_observation_and_explicit_rights(tmp_path):
    cycle = cycle_with_feedback(observed_value=None)
    store = SQLiteCognitiveExperienceStore(tmp_path / "feedback.sqlite3")
    with pytest.raises(ValueError, match="numeric observed_value"):
        cycle.persist_verified_action_feedback(
            store, context(), prediction_id="prediction-1",
            example_id="feedback-3", group_id="prediction-1",
            experience_text="Verified but not numerically scored.",
            license_id="license:owned", rights_verified=True,
        )
    scored = cycle_with_feedback()
    with pytest.raises(PermissionError, match="rights verification"):
        scored.persist_verified_action_feedback(
            store, context(), prediction_id="prediction-1",
            example_id="feedback-4", group_id="prediction-1",
            experience_text="Rights not approved.", license_id="license:owned",
            rights_verified=False,
        )
    assert store.count(context=context()) == 0


def test_observed_value_must_be_finite_and_bounded():
    from core24k.learning.feedback import PredictionOutcome
    with pytest.raises(ValueError, match="[-]1, 1"):
        PredictionOutcome(
            "bad", "prediction-1", "safe", NOW, "source", True,
            "signed", observed_value=1.5,
        )
