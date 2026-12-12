from datetime import datetime, timezone

import pytest

from core24k.cognition.cycle import CognitiveCycle
from core24k.cognition.plan_feedback import PlanObservation
from core24k.data.cognitive_experiences import CognitiveExperienceCorpus, CognitiveTrainingExample
from core24k.training.verified_experience import ingest_verified_plan_experience

NOW = datetime(2026, 12, 12, 12, tzinfo=timezone.utc)


class MemoryResult:
    class Action:
        value = "retained"
    action = Action()


class FakeDurableMemory:
    def __init__(self):
        self.calls = []
    def accept_experience(self, **kwargs):
        self.calls.append(kwargs)
        return MemoryResult()


def make_example(prediction_id="plan-1", action_id="inspect"):
    return CognitiveTrainingExample(
        example_id=f"experience-{prediction_id}",
        group_id=f"feedback:{prediction_id}",
        text=f"Verified plan experience {prediction_id}.",
        action_id=action_id,
        value_target=1.0,
        source="execution-monitor",
        license_id="license:owned",
        rights_verified=True,
    )


def make_cycle():
    cycle = CognitiveCycle()
    cycle.record_action_feedback(
        "planner-v1", prediction_id="plan-1", outcome_id="outcome-1",
        expected_outcome="goal-achieved", observed_outcome="goal-achieved",
        created_at=NOW, observed_at=NOW, source="execution-monitor",
        verified=True, provenance="signed-trace:abc",
    )
    return cycle


def make_observation(*, sequence_match=True, goal=True):
    return PlanObservation(
        prediction_id="plan-1", outcome_id="outcome-1",
        expected_actions=("inspect", "repair"),
        observed_actions=("inspect", "repair") if sequence_match else ("repair", "inspect"),
        action_sequence_match=sequence_match, goal_achieved=goal,
        assessment=None,
    )


def test_verified_successful_exact_trace_enters_memory_and_training():
    cycle, corpus, memory = make_cycle(), CognitiveExperienceCorpus(), FakeDurableMemory()
    result = ingest_verified_plan_experience(
        cycle, corpus, observation=make_observation(), model=object(),
        durable_memory=memory, context=object(),
        input_ids=__import__("torch").tensor([[1, 2]]),
        example=make_example(), occurred_at=NOW,
    )
    assert result.action.value == "retained"
    assert len(memory.calls) == 1
    assert corpus.examples() == (make_example(),)


@pytest.mark.parametrize("observation", [
    make_observation(sequence_match=False),
    make_observation(goal=False),
])
def test_mismatched_trace_or_unachieved_goal_never_reaches_memory_or_training(observation):
    cycle, corpus, memory = make_cycle(), CognitiveExperienceCorpus(), FakeDurableMemory()
    with pytest.raises(PermissionError):
        ingest_verified_plan_experience(
            cycle, corpus, observation=observation, model=object(),
            durable_memory=memory, context=object(),
            input_ids=__import__("torch").tensor([[1, 2]]),
            example=make_example(), occurred_at=NOW,
        )
    assert memory.calls == []
    assert corpus.examples() == ()


def test_unverified_feedback_never_reaches_memory_or_training():
    cycle = CognitiveCycle()
    cycle.record_action_feedback(
        "planner-v1", prediction_id="plan-1", outcome_id="outcome-1",
        expected_outcome="goal-achieved", observed_outcome="goal-achieved",
        created_at=NOW, observed_at=NOW, source="execution-monitor", verified=False,
    )
    memory, corpus = FakeDurableMemory(), CognitiveExperienceCorpus()
    with pytest.raises(PermissionError):
        ingest_verified_plan_experience(
            cycle, corpus, observation=make_observation(), model=object(),
            durable_memory=memory, context=object(),
            input_ids=__import__("torch").tensor([[1, 2]]),
            example=make_example(), occurred_at=NOW,
        )
    assert memory.calls == []
    assert corpus.examples() == ()


def test_deferred_memory_is_not_admitted_to_training():
    class DeferredMemory(FakeDurableMemory):
        def accept_experience(self, **kwargs):
            class Deferred:
                class Action:
                    value = "deferred"
                action = Action()
            self.calls.append(kwargs)
            return Deferred()

    cycle, corpus, memory = make_cycle(), CognitiveExperienceCorpus(), DeferredMemory()
    with pytest.raises(PermissionError, match="retention"):
        ingest_verified_plan_experience(
            cycle, corpus, observation=make_observation(), model=object(),
            durable_memory=memory, context=object(),
            input_ids=__import__("torch").tensor([[1, 2]]),
            example=make_example(), occurred_at=NOW,
        )
    assert corpus.examples() == ()
