from datetime import datetime, timezone

import pytest
import torch

from core24k.auth.session import PrincipalContext, TenantScope
from core24k.profiles.access import ProfilePrincipal
from core24k.cognition.beliefs import BeliefLedger, Evidence, Proposition
from core24k.cognition.cycle import CognitiveCycle
from core24k.cognition.planning import EvidenceGroundedPlanner
from core24k.cognition.projection import proposition_fact
from core24k.cognition.symbolic import ActionOperator, WorldState
from core24k.data.cognitive_experiences import CognitiveExperienceCorpus, CognitiveTrainingExample
from core24k.data.persistent_experiences import SQLiteCognitiveExperienceStore
from core24k.training.verified_experience import ingest_verified_plan_experience

NOW = datetime(2026, 12, 12, 12, tzinfo=timezone.utc)


class FakeDurableMemory:
    def __init__(self, action="retained"):
        self.calls, self.action = [], action
    def accept_experience(self, **kwargs):
        self.calls.append(kwargs)
        return type("Result", (), {"action": type("Action", (), {"value": self.action})()})()


def context():
    return PrincipalContext(
        principal=ProfilePrincipal("tenant-a"),
        tenant=TenantScope("tenant-a"), issuer="https://issuer.example",
        audience="24k-tests", expires_at=2_000_000_000,
    )


def make_example(value_target=1.0):
    return CognitiveTrainingExample(
        example_id="experience-p1", group_id="feedback:p1",
        text="Verified execution completed the declared task.",
        action_id="complete-task", value_target=value_target, source="execution-monitor",
        license_id="license:owned", rights_verified=True,
    )


def setup_observation(*, verified=True, success=True, actions=None):
    ready, done = Proposition("task", "state", "ready"), Proposition("task", "state", "done")
    beliefs = BeliefLedger()
    beliefs.add(Evidence("ready-evidence", ready, "test", 0.95, NOW, True, "fixture"))
    operator = ActionOperator("complete-task", frozenset({proposition_fact(ready)}),
                              frozenset({proposition_fact(done)}))
    plan = EvidenceGroundedPlanner().plan(
        beliefs, known_propositions=(ready, done), goals=(done,), actions=(operator,)
    )
    cycle = CognitiveCycle()
    cycle.record_plan("p1", "planner-v1", plan, created_at=NOW)
    observation = cycle.observe_plan(
        "p1", outcome_id="o1",
        observed_actions=actions if actions is not None else ("complete-task",),
        final_state=WorldState(frozenset({proposition_fact(done)}) if success else frozenset()),
        observed_at=NOW, source="execution-monitor", verified=verified,
        provenance="signed-trace:p1" if verified else None,
    )
    return cycle, observation


def ingest(cycle, observation, corpus, memory, example=None, experience_store=None):
    return ingest_verified_plan_experience(
        cycle, corpus, observation=observation, model=object(),
        durable_memory=memory, context=context(), input_ids=torch.tensor([[1, 2]]),
        example=example or make_example(), occurred_at=NOW, experience_store=experience_store,
    )


def test_verified_success_with_exact_trace_is_positive_training_experience(tmp_path):
    cycle, observation = setup_observation()
    corpus, memory = CognitiveExperienceCorpus(), FakeDurableMemory()
    store = SQLiteCognitiveExperienceStore(tmp_path / "experiences.sqlite3")
    result = ingest(cycle, observation, corpus, memory, experience_store=store)
    assert result.action.value == "retained"
    assert len(memory.calls) == 1
    assert corpus.examples() == (make_example(1.0),)
    assert store.load(context=context()).examples() == (make_example(1.0),)


@pytest.mark.parametrize("kwargs", [
    {"success": False},
    {"actions": ("manual-completion",)},
])
def test_verified_failure_or_action_deviation_becomes_negative_experience(kwargs, tmp_path):
    cycle, observation = setup_observation(**kwargs)
    corpus, memory = CognitiveExperienceCorpus(), FakeDurableMemory()
    store = SQLiteCognitiveExperienceStore(tmp_path / "experiences.sqlite3")
    negative = make_example(0.0)
    ingest(cycle, observation, corpus, memory, negative, store)
    assert len(memory.calls) == 1
    assert corpus.examples() == (negative,)
    assert store.load(context=context()).examples() == (negative,)


def test_unverified_execution_never_enters_learning(tmp_path):
    cycle, observation = setup_observation(verified=False)
    corpus, memory = CognitiveExperienceCorpus(), FakeDurableMemory()
    store = SQLiteCognitiveExperienceStore(tmp_path / "experiences.sqlite3")
    with pytest.raises(PermissionError):
        ingest(cycle, observation, corpus, memory, experience_store=store)
    assert memory.calls == []
    assert corpus.examples() == ()
    assert store.count(context=context()) == 0


def test_forged_plan_or_outcome_reference_is_rejected():
    from dataclasses import replace
    cycle, observation = setup_observation()
    forged = replace(observation, expected_actions=("forged-action",))
    with pytest.raises(PermissionError, match="expected actions"):
        ingest(cycle, forged, CognitiveExperienceCorpus(), FakeDurableMemory())
    forged = replace(observation, outcome_id="other-outcome")
    with pytest.raises(PermissionError, match="canonical ledger outcome"):
        ingest(cycle, forged, CognitiveExperienceCorpus(), FakeDurableMemory())
    forged = replace(observation, observed_actions=("manual",), action_sequence_match=False)
    with pytest.raises(PermissionError, match="canonical recorded execution trace"):
        ingest(cycle, forged, CognitiveExperienceCorpus(), FakeDurableMemory())


def test_success_cannot_be_mislabeled_as_negative_and_failed_plan_cannot_be_positive():
    cycle, observation = setup_observation()
    with pytest.raises(ValueError, match="value_target=1.0"):
        ingest(cycle, observation, CognitiveExperienceCorpus(), FakeDurableMemory(), make_example(0.0))
    cycle, observation = setup_observation(success=False)
    with pytest.raises(ValueError, match="value_target=0.0"):
        ingest(cycle, observation, CognitiveExperienceCorpus(), FakeDurableMemory(), make_example(1.0))


def test_deferred_memory_is_not_admitted_to_training_or_durable_corpus(tmp_path):
    cycle, observation = setup_observation()
    corpus, memory = CognitiveExperienceCorpus(), FakeDurableMemory("deferred")
    store = SQLiteCognitiveExperienceStore(tmp_path / "experiences.sqlite3")
    with pytest.raises(PermissionError, match="retention"):
        ingest(cycle, observation, corpus, memory, experience_store=store)
    assert corpus.examples() == ()
    assert store.count(context=context()) == 0


def test_existing_durable_example_is_rejected_before_memory_mutation(tmp_path):
    cycle, observation = setup_observation()
    corpus, memory = CognitiveExperienceCorpus(), FakeDurableMemory()
    store = SQLiteCognitiveExperienceStore(tmp_path / "experiences.sqlite3")
    store.append(make_example(), context=context())
    with pytest.raises(ValueError, match="already exists"):
        ingest(cycle, observation, corpus, memory, experience_store=store)
    assert memory.calls == []
    assert corpus.examples() == ()
