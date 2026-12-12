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
