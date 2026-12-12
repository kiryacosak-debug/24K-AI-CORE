from types import SimpleNamespace

import pytest
import torch

from core24k.auth.session import PrincipalContext, TenantScope
from core24k.profiles.access import ProfilePrincipal
from core24k.data.cognitive_experiences import ActionOntology, CognitiveExperienceCorpus, CognitiveTrainingExample
from core24k.data.persistent_experiences import SQLiteCognitiveExperienceStore
from core24k.training import persistent_learning


def make_context():
    return PrincipalContext(
        principal=ProfilePrincipal("tenant-a"),
        tenant=TenantScope("tenant-a"), issuer="https://issuer.example",
        audience="24k-tests", expires_at=2_000_000_000,
    )


def populate(store, context):
    for index in range(3):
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
    promotion = SimpleNamespace(promoted=False)
    training = SimpleNamespace(promotion=promotion)
    monkeypatch.setattr(persistent_learning, "learn_and_promote", lambda *a, **k: training)
    def unexpected_save(**kwargs):
        raise AssertionError("unpromoted candidate must never be checkpointed")
    monkeypatch.setattr(persistent_learning, "save_promoted_cognitive_checkpoint", unexpected_save)

    result = persistent_learning.train_from_persistent_experiences(
        store=store, context=context, active_model=object(),
        ontology=ActionOntology("actions-v1", ("inspect",)),
        device=torch.device("cpu"), model_id="24k-core",
        candidate_version="candidate-1", checkpoint_store=object(),
        version_registry=object(),
    )
    assert result.experience_count == 3
    assert result.registered_version is None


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
            store=store, context=make_context(), active_model=object(),
            ontology=ActionOntology("actions-v1", ("inspect",)),
            device=torch.device("cpu"), model_id="24k-core",
            candidate_version="candidate-1", checkpoint_store=object(),
            version_registry=object(),
        )
