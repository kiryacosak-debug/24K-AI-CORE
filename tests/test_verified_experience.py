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


def make_example():
    return CognitiveTrainingExample(
        example_id="experience-p1", group_id="feedback:p1",
        text="Verified execution completed the declared task.",
        action_id="complete-task", value_target=1.0, source="execution-monitor",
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


def ingest(cycle, observation, corpus, memory, experience_store=None):
    return ingest_verified_plan_experience(
        cycle, corpus, observation=observation, model=object(),
        durable_memory=memory, context=context(), input_ids=torch.tensor([[1, 2]]),
        example=make_example(), occurred_at=NOW, experience_store=experience_store,
    )


def test_only_canonical_verified_success_enters_memory_ram_and_durable_corpus(tmp_path):
    cycle, observation = setup_observation()
    corpus, memory = CognitiveExperienceCorpus(), FakeDurableMemory()
    store = SQLiteCognitiveExperienceStore(tmp_path / "experiences.sqlite3")
    result = ingest(cycle, observation, corpus, memory, store)
    assert result.action.value == "retained"
    assert len(memory.calls) == 1
    assert corpus.examples() == (make_example(),)
    assert store.load(context=context()).examples() == (make_example(),)


@pytest.mark.parametrize("kwargs", [
    {"success": False},
    {"actions": ("manual-completion",)},
    {"verified": False},
])
def test_failed_alternative_or_unverified_execution_never_enters_learning(kwargs, tmp_path):
    cycle, observation = setup_observation(**kwargs)
    corpus, memory = CognitiveExperienceCorpus(), FakeDurableMemory()
    store = SQLiteCognitiveExperienceStore(tmp_path / "experiences.sqlite3")
    with pytest.raises(PermissionError):
        ingest(cycle, observation, corpus, memory, store)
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


def test_deferred_memory_is_not_admitted_to_training_or_durable_corpus(tmp_path):
    cycle, observation = setup_observation()
    corpus, memory = CognitiveExperienceCorpus(), FakeDurableMemory("deferred")
    store = SQLiteCognitiveExperienceStore(tmp_path / "experiences.sqlite3")
    with pytest.raises(PermissionError, match="retention"):
        ingest(cycle, observation, corpus, memory, store)
    assert corpus.examples() == ()
    assert store.count(context=context()) == 0
