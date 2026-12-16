from types import SimpleNamespace

import pytest
import torch

import core24k.training.persistent_cycle as persistent_cycle
import core24k.training.persistent_learning as persistent_learning
from core24k.auth.session import PrincipalContext, TenantScope
from core24k.data.cognitive_experiences import ActionOntology, CognitiveTrainingExample
from core24k.data.persistent_experiences import SQLiteCognitiveExperienceStore
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.profiles.access import ProfilePrincipal
from core24k.training.controlled_learning import ControlledLearningResult
from core24k.training.learning_history import InMemoryLearningCycleLedger
from core24k.training.causal_memory import InMemoryCausalLearningMemory


def make_context():
    return PrincipalContext(
        principal=ProfilePrincipal(user_id="tenant-a", is_admin=False),
        tenant=TenantScope("tenant-a"), issuer="issuer",
        audience="24k-tests", expires_at=2_000_000_000,
    )


def make_metrics():
    return SimpleNamespace(
        examples=10, action_accuracy=0.5, value_mae=0.4, value_rmse=0.5,
        per_action_accuracy=(("observe", 0.5, 10),),
    )


def make_promotion(promoted):
    return SimpleNamespace(
        promoted=promoted,
        reasons=() if promoted else ("no measurable gain",),
        baseline_sha256="a" * 64, candidate_sha256="b" * 64,
        baseline=make_metrics(), candidate=make_metrics(),
    )


def make_model():
    return NativeCognitiveCore(
        vocab_size=512, width=16, depth=1, heads=4,
        max_sequence_length=32, num_actions=1,
    )


def add_experience(store):
    store.append(CognitiveTrainingExample(
        example_id="experience-1", group_id="group-1", text="A verified event.",
        action_id="observe", value_target=1.0, source="owned",
        license_id="license:owned", rights_verified=True,
    ), context=make_context())


def test_component_aware_replay_priorities_normalize_task_scales_and_bound_scores():
    priorities = persistent_learning._component_aware_replay_priorities(
        {"easy": 0.5, "hard-language": 1.0, "hard-video": 1.0},
        {
            "easy": {"language": 1.0, "video_transition": 0.01},
            "hard-language": {"language": 4.0, "video_transition": 0.01},
            "hard-video": {"language": 1.0, "video_transition": 0.08},
        },
        task_emphasis={"language": 1.2, "video_transition": 1.0},
    )
    assert priorities["hard-language"] > priorities["easy"]
    assert priorities["hard-video"] > priorities["easy"]
    assert all(0.25 <= score <= 4.0 for score in priorities.values())


def test_component_aware_replay_priorities_reject_invalid_task_emphasis():
    with pytest.raises(ValueError, match="unknown replay task"):
        persistent_learning._component_aware_replay_priorities(
            {"example": 1.0}, {"example": {"language": 1.0}},
            task_emphasis={"unknown": 1.0},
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
            cycle_ledger=InMemoryLearningCycleLedger(),
        )
    assert called == []


def test_persistent_cycle_registers_and_audits_only_a_promoted_candidate(tmp_path, monkeypatch):
    store = SQLiteCognitiveExperienceStore(tmp_path / "experiences.sqlite3")
    add_experience(store)
    promotion = make_promotion(True)
    learning = ControlledLearningResult(
        splits={"train": 1, "validation": 1, "test": 1},
        tokenizer_vocab_size=259, training_history=(), promotion=promotion,
    )
    monkeypatch.setattr(persistent_cycle, "learn_and_promote",
                        lambda *args, **kwargs: learning)
    sentinel = SimpleNamespace(artifact_ref="private/tenant-a/core/v2/checkpoint.pt")
    calls = []
    def save(**kwargs):
        calls.append(kwargs)
        return sentinel
    monkeypatch.setattr(persistent_cycle, "save_promoted_cognitive_checkpoint", save)

    ledger = InMemoryLearningCycleLedger()
    result = persistent_cycle.run_persistent_learning_cycle(
        make_model(), store, context=make_context(),
        ontology=ActionOntology("actions", ("observe",)),
        device=torch.device("cpu"), model_id="core", version="v2",
        checkpoint_store=object(), version_registry=object(), cycle_ledger=ledger,
    )
    assert result.corpus_examples == 1
    assert result.registered_version is sentinel
    assert len(calls) == 1
    assert calls[0]["promotion"] is promotion
    assert result.cycle_record.status == "candidate_registered"
    assert ledger.list(context=make_context(), model_id="core") == (result.cycle_record,)


def test_persistent_cycle_audits_rejection_without_checkpointing(tmp_path, monkeypatch):
    store = SQLiteCognitiveExperienceStore(tmp_path / "experiences.sqlite3")
    add_experience(store)
    learning = ControlledLearningResult(
        splits={"train": 1, "validation": 1, "test": 1},
        tokenizer_vocab_size=259, training_history=(),
        promotion=make_promotion(False),
    )
    monkeypatch.setattr(persistent_cycle, "learn_and_promote",
                        lambda *args, **kwargs: learning)
    def must_not_save(**kwargs):
        raise AssertionError("rejected candidate must never be checkpointed")
    monkeypatch.setattr(persistent_cycle, "save_promoted_cognitive_checkpoint", must_not_save)

    ledger = InMemoryLearningCycleLedger()
    result = persistent_cycle.run_persistent_learning_cycle(
        make_model(), store, context=make_context(),
        ontology=ActionOntology("actions", ("observe",)),
        device=torch.device("cpu"), model_id="core", version="v3",
        checkpoint_store=object(), version_registry=object(), cycle_ledger=ledger,
    )
    assert result.registered_version is None
    assert result.cycle_record.status == "candidate_rejected"
    assert ledger.list(context=make_context(), model_id="core") == (result.cycle_record,)



def test_persistent_cycle_skips_identical_dataset_without_retraining_or_checkpointing(tmp_path, monkeypatch):
    store = SQLiteCognitiveExperienceStore(tmp_path / "experiences.sqlite3")
    add_experience(store)
    ledger = InMemoryLearningCycleLedger()
    promotion = make_promotion(False)
    learning = ControlledLearningResult(
        splits={"train": 1, "validation": 1, "test": 1},
        tokenizer_vocab_size=259, training_history=(), promotion=promotion,
    )
    calls = []
    monkeypatch.setattr(
        persistent_cycle, "learn_and_promote",
        lambda *args, **kwargs: (calls.append(True) or learning),
    )
    first = persistent_cycle.run_persistent_learning_cycle(
        make_model(), store, context=make_context(),
        ontology=ActionOntology("actions", ("observe",)),
        device=torch.device("cpu"), model_id="core", version="v4",
        checkpoint_store=object(), version_registry=object(), cycle_ledger=ledger,
    )
    assert first.learning is learning
    assert first.skipped_unchanged_dataset is False
    second = persistent_cycle.run_persistent_learning_cycle(
        make_model(), store, context=make_context(),
        ontology=ActionOntology("actions", ("observe",)),
        device=torch.device("cpu"), model_id="core", version="v5",
        checkpoint_store=object(), version_registry=object(), cycle_ledger=ledger,
    )
    assert second.learning is None
    assert second.registered_version is None
    assert second.skipped_unchanged_dataset is True
    assert second.cycle_record is first.cycle_record
    assert calls == [True]
    assert ledger.list(context=make_context(), model_id="core") == (first.cycle_record,)



def test_persistent_cycle_trains_new_examples_with_bounded_deterministic_replay(tmp_path, monkeypatch):
    store = SQLiteCognitiveExperienceStore(tmp_path / "incremental.sqlite3")
    add_experience(store)
    ledger = InMemoryLearningCycleLedger()
    promotion = make_promotion(True)
    learning = ControlledLearningResult(
        splits={"train": 1, "validation": 1, "test": 1},
        tokenizer_vocab_size=259, training_history=(), promotion=promotion,
    )
    calls = []
    def learn(*args, **kwargs):
        calls.append(kwargs)
        return learning
    monkeypatch.setattr(persistent_cycle, "learn_and_promote", learn)
    monkeypatch.setattr(
        persistent_cycle, "save_promoted_cognitive_checkpoint",
        lambda **kwargs: SimpleNamespace(artifact_ref="private/core/accepted.pt"),
    )
    first = persistent_cycle.run_persistent_learning_cycle(
        make_model(), store, context=make_context(),
        ontology=ActionOntology("actions", ("observe",)),
        device=torch.device("cpu"), model_id="core", version="v6",
        checkpoint_store=object(), version_registry=object(), cycle_ledger=ledger,
    )
    store.append(CognitiveTrainingExample(
        example_id="experience-2", group_id="new-group-0", text="A newly observed owned event.",
        action_id="observe", value_target=0.5, source="owned",
        license_id="license:owned", rights_verified=True,
    ), context=make_context())
    second = persistent_cycle.run_persistent_learning_cycle(
        make_model(), store, context=make_context(),
        ontology=ActionOntology("actions", ("observe",)),
        device=torch.device("cpu"), model_id="core", version="v7",
        checkpoint_store=object(), version_registry=object(), cycle_ledger=ledger,
    )
    assert len(calls) == 2
    selected = calls[1]["training_example_ids"]
    assert selected is not None
    assert "experience-2" in selected
    assert second.incremental_new_examples == 1
    assert second.replay_examples <= 256
    assert second.skipped_unchanged_dataset is False
    assert first.cycle_record.example_ids == ("experience-1",)
    assert second.cycle_record.example_ids == ("experience-1", "experience-2")
    assert second.longitudinal_comparison is not None
    assert second.longitudinal_comparison.comparable is True
    assert second.longitudinal_comparison.status == "stable"



def test_persistent_cycle_records_intervention_and_returns_prior_precedents(tmp_path, monkeypatch):
    store = SQLiteCognitiveExperienceStore(tmp_path / "causal.sqlite3")
    add_experience(store)
    learning = ControlledLearningResult(
        splits={"train": 1, "validation": 1, "test": 1},
        tokenizer_vocab_size=259, training_history=(),
        promotion=make_promotion(False),
    )
    monkeypatch.setattr(persistent_cycle, "learn_and_promote",
                        lambda *args, **kwargs: learning)
    memory = InMemoryCausalLearningMemory()
    result = persistent_cycle.run_persistent_learning_cycle(
        make_model(), store, context=make_context(),
        ontology=ActionOntology("actions", ("observe",)),
        device=torch.device("cpu"), model_id="core", version="causal-v1",
        checkpoint_store=object(), version_registry=object(),
        cycle_ledger=InMemoryLearningCycleLedger(), causal_memory=memory,
    )
    assert result.prior_intervention_precedent.matching_cycles == 0
    matches = memory.similar(
        context=make_context(), model_id="core",
        benchmark_sha256=result.cycle_record.benchmark_sha256,
        intervention_sha256=next(iter(memory._records.values())).intervention_sha256,
    )
    assert len(matches) == 1
    assert matches[0].cycle_id == result.cycle_record.cycle_id
    assert matches[0].outcome == "uncompared"
