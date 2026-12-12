from types import SimpleNamespace

import pytest
import torch

from core24k.auth.session import PrincipalContext, TenantScope
from core24k.profiles.access import ProfilePrincipal
from core24k.data.cognitive_experiences import ActionOntology, CognitiveTrainingExample
from core24k.data.persistent_experiences import SQLiteCognitiveExperienceStore
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.training import persistent_learning


def make_context():
    return PrincipalContext(
        principal=ProfilePrincipal("tenant-a"),
        tenant=TenantScope("tenant-a"), issuer="https://issuer.example",
        audience="24k-tests", expires_at=2_000_000_000,
    )


def make_model():
    return NativeCognitiveCore(
        vocab_size=300, width=16, depth=1, heads=4,
        max_sequence_length=32, num_actions=1,
    )


def populate(store, context):
    for index in range(100):
        store.append(CognitiveTrainingExample(
            example_id=f"e{index}", group_id=f"g{index}",
            text=f"Unique verified training experience number {index}.",
            action_id="inspect", value_target=0.5 + index / 10,
            source="owned-monitor", license_id="license:owned",
            rights_verified=True,
        ), context=context)


def test_non_promoted_candidate_is_not_checkpointed_or_registered(tmp_path, monkeypatch):
    context = make_context()
    store = SQLiteCognitiveExperienceStore(tmp_path / "experiences.sqlite3")
    populate(store, context)
    training = SimpleNamespace(promotion=SimpleNamespace(promoted=False))
    monkeypatch.setattr(persistent_learning, "learn_and_promote", lambda *a, **k: training)
    monkeypatch.setattr(
        persistent_learning, "save_promoted_cognitive_checkpoint",
        lambda **kwargs: pytest.fail("unpromoted candidate must never be checkpointed"),
    )
    result = persistent_learning.train_from_persistent_experiences(
        store=store, context=context, active_model=make_model(),
        ontology=ActionOntology("actions-v1", ("inspect",)),
        device=torch.device("cpu"), model_id="24k-core",
        candidate_version="candidate-1", checkpoint_store=object(),
        version_registry=object(),
    )
    assert result.experience_count == 100
    assert result.registered_version is None


def test_promoted_candidate_is_registered_but_not_activated(tmp_path, monkeypatch):
    context = make_context()
    store = SQLiteCognitiveExperienceStore(tmp_path / "experiences.sqlite3")
    populate(store, context)
    promotion = SimpleNamespace(promoted=True)
    training = SimpleNamespace(promotion=promotion)
    monkeypatch.setattr(persistent_learning, "learn_and_promote", lambda *a, **k: training)
    calls = []
    record = object()
    def save(**kwargs):
        calls.append(kwargs)
        return record
    monkeypatch.setattr(persistent_learning, "save_promoted_cognitive_checkpoint", save)

    result = persistent_learning.train_from_persistent_experiences(
        store=store, context=context, active_model=make_model(),
        ontology=ActionOntology("actions-v1", ("inspect",)),
        device=torch.device("cpu"), model_id="24k-core",
        candidate_version="candidate-2", checkpoint_store="private-store",
        version_registry="version-registry",
    )
    assert result.registered_version is record
    assert calls[0]["promotion"] is promotion
    assert calls[0]["version"] == "candidate-2"


def test_too_few_independent_experiences_does_not_start_training(tmp_path, monkeypatch):
    store = SQLiteCognitiveExperienceStore(tmp_path / "experiences.sqlite3")
    store.append(CognitiveTrainingExample(
        example_id="e1", group_id="g1", text="One verified experience.",
        action_id="inspect", value_target=0.5, source="owned-monitor",
        license_id="license:owned", rights_verified=True,
    ), context=make_context())
    monkeypatch.setattr(
        persistent_learning, "learn_and_promote",
        lambda *a, **k: pytest.fail("training must not start below minimum corpus size"),
    )
    with pytest.raises(ValueError, match="three independent"):
        persistent_learning.train_from_persistent_experiences(
            store=store, context=make_context(), active_model=make_model(),
            ontology=ActionOntology("actions-v1", ("inspect",)),
            device=torch.device("cpu"), model_id="24k-core",
            candidate_version="candidate-1", checkpoint_store=object(),
            version_registry=object(),
        )

def test_observed_policy_error_participates_in_adaptive_replay_priority():
    priorities = persistent_learning._component_aware_replay_priorities(
        {"good": 1.0, "policy_miss": 1.0},
        {
            "good": {"action_outcome_policy": 0.1},
            "policy_miss": {"action_outcome_policy": 2.0},
        },
        task_emphasis={"action_outcome_policy": 1.5},
    )
    assert priorities["policy_miss"] > priorities["good"]


def test_forecast_policy_alignment_error_participates_in_adaptive_replay_priority():
    priorities = persistent_learning._component_aware_replay_priorities(
        {"aligned": 1.0, "forecast_policy_mismatch": 1.0},
        {
            "aligned": {"action_utility_alignment": 0.05},
            "forecast_policy_mismatch": {"action_utility_alignment": 1.5},
        },
        task_emphasis={"action_utility_alignment": 1.4},
    )
    assert priorities["forecast_policy_mismatch"] > priorities["aligned"]


def test_confidence_calibration_error_participates_in_adaptive_replay_priority():
    priorities = persistent_learning._component_aware_replay_priorities(
        {"calibrated": 1.0, "miscalibrated": 1.0},
        {
            "calibrated": {"action_confidence_calibration": 0.02},
            "miscalibrated": {"action_confidence_calibration": 0.9},
        },
        task_emphasis={"action_confidence_calibration": 1.3},
    )
    assert priorities["miscalibrated"] > priorities["calibrated"]


def test_verified_feedback_orchestrator_persists_then_trains_incremental_candidate(tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone
    from core24k.cognition.cycle import CognitiveCycle
    from core24k.learning.feedback import FeedbackTrainingSpec
    context = make_context()
    store = SQLiteCognitiveExperienceStore(tmp_path / "feedback-orchestrator.sqlite3")
    cycle = CognitiveCycle()
    now = datetime(2026, 12, 12, tzinfo=timezone.utc)
    for index, value in enumerate((0.2, 0.7, -0.4, 0.9, -0.1, 0.4, 0.3, -0.6, 0.8, 0.5)):
        cycle.record_action_feedback(
            "inspect", prediction_id=f"orch-p{index}", outcome_id=f"orch-o{index}",
            expected_outcome="safe", observed_outcome="safe",
            created_at=now, observed_at=now + timedelta(minutes=1),
            source="owned-benchmark", verified=True, provenance="signed",
            observed_value=value,
        )
    specs = tuple(
        FeedbackTrainingSpec(
            prediction_id=f"orch-p{index}", example_id=f"orch-e{index}",
            group_id=f"feedback-g{index}", experience_text=f"Unique orchestrated experience {index}.",
            license_id="license:owned", rights_verified=True,
        ) for index in range(10)
    )
    captured = {}
    sentinel = object()
    def fake_train(**kwargs):
        captured.update(kwargs)
        return sentinel
    monkeypatch.setattr(persistent_learning, "train_from_persistent_experiences", fake_train)
    result = persistent_learning.train_from_verified_feedback(
        ledger=cycle.learning_ledger, feedback_records=specs,
        store=store, context=context, active_model=make_model(),
        ontology=ActionOntology("actions-v1", ("inspect",)),
        device=torch.device("cpu"), model_id="24k-core",
        candidate_version="feedback-candidate-1", checkpoint_store=object(),
        version_registry=object(),
    )
    assert result.ready is True
    assert result.training_result is sentinel
    assert len(result.persisted_example_ids) == 10
    assert result.train_example_ids
    assert set(result.train_example_ids) == captured["training_example_ids"]
    assert store.count(context=context) == 10


def test_feedback_orchestrator_rejects_unknown_action_before_persistence(tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone
    from core24k.cognition.cycle import CognitiveCycle
    from core24k.learning.feedback import FeedbackTrainingSpec
    context = make_context()
    store = SQLiteCognitiveExperienceStore(tmp_path / "feedback-unknown-action.sqlite3")
    cycle = CognitiveCycle()
    now = datetime(2026, 12, 12, tzinfo=timezone.utc)
    for index in range(10):
        cycle.record_action_feedback(
            "unknown-action", prediction_id=f"unknown-p{index}", outcome_id=f"unknown-o{index}",
            expected_outcome="safe", observed_outcome="safe",
            created_at=now, observed_at=now + timedelta(minutes=1),
            source="owned-benchmark", verified=True, provenance="signed",
            observed_value=0.5,
        )
    specs = tuple(
        FeedbackTrainingSpec(
            prediction_id=f"unknown-p{index}", example_id=f"unknown-e{index}",
            group_id=f"feedback-g{index}", experience_text=f"Unique unknown action example {index}.",
            license_id="license:owned", rights_verified=True,
        ) for index in range(10)
    )
    with pytest.raises(ValueError, match="absent from the action ontology"):
        persistent_learning.train_from_verified_feedback(
            ledger=cycle.learning_ledger, feedback_records=specs,
            store=store, context=context, active_model=make_model(),
            ontology=ActionOntology("actions-v1", ("inspect",)),
            device=torch.device("cpu"), model_id="24k-core",
            candidate_version="feedback-candidate-invalid", checkpoint_store=object(),
            version_registry=object(),
        )
    assert store.count(context=context) == 0


def test_verified_feedback_accumulates_durably_before_training_threshold(tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone
    from core24k.cognition.cycle import CognitiveCycle
    from core24k.learning.feedback import FeedbackTrainingSpec
    context = make_context()
    store = SQLiteCognitiveExperienceStore(tmp_path / "feedback-accumulate.sqlite3")
    cycle = CognitiveCycle()
    now = datetime(2026, 12, 12, tzinfo=timezone.utc)
    cycle.record_action_feedback(
        "inspect", prediction_id="early-p", outcome_id="early-o",
        expected_outcome="safe", observed_outcome="safe",
        created_at=now, observed_at=now + timedelta(minutes=1),
        source="owned-benchmark", verified=True, provenance="signed",
        observed_value=0.8,
    )
    monkeypatch.setattr(
        persistent_learning, "train_from_persistent_experiences",
        lambda **kwargs: pytest.fail("training must wait for independent held-out groups"),
    )
    result = persistent_learning.train_from_verified_feedback(
        ledger=cycle.learning_ledger,
        feedback_records=(FeedbackTrainingSpec(
            prediction_id="early-p", example_id="early-e", group_id="early-g",
            experience_text="One verified early experience.", license_id="license:owned",
            rights_verified=True,
        ),),
        store=store, context=context, active_model=make_model(),
        ontology=ActionOntology("actions-v1", ("inspect",)),
        device=torch.device("cpu"), model_id="24k-core",
        candidate_version="early-feedback-candidate", checkpoint_store=object(),
        version_registry=object(),
    )
    assert result.ready is False
    assert result.training_result is None
    assert result.deferred_reason == "collecting_independent_groups:1/3"
    assert result.persisted_example_ids == ("early-e",)
    assert store.count(context=context) == 1
