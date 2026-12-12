from types import SimpleNamespace

import pytest
import torch

import core24k.training.persistent_cycle as persistent_cycle
from core24k.auth.session import PrincipalContext, TenantScope
from core24k.data.cognitive_experiences import (
    ActionOntology, CognitiveTrainingExample,
)
from core24k.data.persistent_experiences import SQLiteCognitiveExperienceStore
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.profiles.access import ProfilePrincipal
from core24k.training.controlled_learning import ControlledLearningResult


def make_context():
    return PrincipalContext(
        principal=ProfilePrincipal(user_id="tenant-a", is_admin=False),
        tenant=TenantScope("tenant-a"), issuer="issuer",
        audience="24k-tests", expires_at=2_000_000_000,
    )


def make_model():
    return NativeCognitiveCore(
        vocab_size=512, width=16, depth=1, heads=4,
        max_sequence_length=32, num_actions=1,
    )


def test_persistent_cycle_fails_closed_without_ready_experiences(tmp_path, monkeypatch):
    store = SQLiteCognitiveExperienceStore(tmp_path / "empty.sqlite3")
    called = []
    monkeypatch.setattr(persistent_cycle, "learn_and_promote",
                        lambda *args, **kwargs: called.append(True))
    with pytest.raises(ValueError, match="no ready"):
        persistent_cycle.run_persistent_learning_cycle(
            make_model(), store, context=make_context(),
            ontology=ActionOntology("actions", ("observe",)),
            device=torch.device("cpu"), model_id="core", version="v1",
            checkpoint_store=object(), version_registry=object(),
        )
    assert called == []


def test_persistent_cycle_registers_only_a_promoted_candidate(tmp_path, monkeypatch):
    store = SQLiteCognitiveExperienceStore(tmp_path / "experiences.sqlite3")
    store.append(CognitiveTrainingExample(
        example_id="experience-1", group_id="group-1", text="A verified event.",
        action_id="observe", value_target=1.0, source="owned",
        license_id="license:owned", rights_verified=True,
    ), context=make_context())
    promotion = SimpleNamespace(promoted=True)
    learning = ControlledLearningResult(
        splits={"train": 1, "validation": 1, "test": 1},
        tokenizer_vocab_size=259, training_history=(), promotion=promotion,
    )
    monkeypatch.setattr(persistent_cycle, "learn_and_promote",
                        lambda *args, **kwargs: learning)
    sentinel = object()
    calls = []
    def save(**kwargs):
        calls.append(kwargs)
        return sentinel
    monkeypatch.setattr(persistent_cycle, "save_promoted_cognitive_checkpoint", save)

    result = persistent_cycle.run_persistent_learning_cycle(
        make_model(), store, context=make_context(),
        ontology=ActionOntology("actions", ("observe",)),
        device=torch.device("cpu"), model_id="core", version="v2",
        checkpoint_store=object(), version_registry=object(),
    )
    assert result.corpus_examples == 1
    assert result.registered_version is sentinel
    assert len(calls) == 1
    assert calls[0]["promotion"] is promotion


def test_persistent_cycle_never_registers_a_rejected_candidate(tmp_path, monkeypatch):
    store = SQLiteCognitiveExperienceStore(tmp_path / "experiences.sqlite3")
    store.append(CognitiveTrainingExample(
        example_id="experience-1", group_id="group-1", text="A verified event.",
        action_id="observe", value_target=1.0, source="owned",
        license_id="license:owned", rights_verified=True,
    ), context=make_context())
    learning = ControlledLearningResult(
        splits={"train": 1, "validation": 1, "test": 1},
        tokenizer_vocab_size=259, training_history=(),
        promotion=SimpleNamespace(promoted=False),
    )
    monkeypatch.setattr(persistent_cycle, "learn_and_promote",
                        lambda *args, **kwargs: learning)
    def must_not_save(**kwargs):
        raise AssertionError("rejected candidate must never be checkpointed")
    monkeypatch.setattr(persistent_cycle, "save_promoted_cognitive_checkpoint", must_not_save)

    result = persistent_cycle.run_persistent_learning_cycle(
        make_model(), store, context=make_context(),
        ontology=ActionOntology("actions", ("observe",)),
        device=torch.device("cpu"), model_id="core", version="v3",
        checkpoint_store=object(), version_registry=object(),
    )
    assert result.registered_version is None
