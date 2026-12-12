from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
import torch

from core24k.cognition.beliefs import Evidence, Proposition
from core24k.cognition.cycle import CognitiveCycle
from core24k.cognition.projection import proposition_fact
from core24k.cognition.symbolic import ActionOperator
from core24k.data.cognitive_experiences import ActionOntology
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.runtime.cognitive_agent import NativeCognitiveAgent
from core24k.tokenization import NativeBPETokenizer

NOW = datetime(2026, 12, 12, 12, tzinfo=timezone.utc)


class FakeServing:
    def __init__(self, model):
        self._snapshot = SimpleNamespace(
            model=model, version=SimpleNamespace(version="1.2.0"),
        )

    def snapshot(self):
        return self._snapshot


def build_agent(*, memory=None, num_actions=2):
    tokenizer = NativeBPETokenizer.train(
        ["task ready complete finish wait reason plan"], vocab_size=300,
    )
    model = NativeCognitiveCore(
        vocab_size=max(300, tokenizer.vocab_size), width=16, depth=1,
        heads=2, max_sequence_length=32, num_actions=num_actions,
    )
    cycle = CognitiveCycle(associative_memory=memory)
    ontology = ActionOntology("test-actions-v1", ("finish", "wait"))
    return NativeCognitiveAgent(
        serving=FakeServing(model), cycle=cycle,
        tokenizer=tokenizer, ontology=ontology,
    ), cycle, model


def grounded_task(cycle):
    ready = Proposition("task", "state", "ready")
    done = Proposition("task", "state", "done")
    cycle.beliefs.add(Evidence(
        "ready-proof", ready, "verified-input", 0.99, NOW, True, "signed",
    ))
    finish = ActionOperator(
        "finish", frozenset({proposition_fact(ready)}),
        frozenset({proposition_fact(done)}),
    )
    wait = ActionOperator(
        "wait", frozenset({proposition_fact(ready)}),
        frozenset({proposition_fact(ready)}),
    )
    return ready, done, finish, wait


def test_native_agent_fuses_model_scores_with_evidence_grounded_planning():
    agent, cycle, _ = build_agent()
    _, done, finish, wait = grounded_task(cycle)
    result = agent.reason(
        "Task is ready. Reach done state.", known_propositions=(
            Proposition("task", "state", "ready"), done,
        ), goals=(done,), actions=(finish, wait),
        plan_id="plan-native-1", strategy_id="native-agent-v1", created_at=NOW,
    )
    assert result.model_version == "1.2.0"
    assert result.plan.plan.reached_goal
    assert result.plan.plan.actions == ("finish",)
    assert result.selected_action_id == "finish"
    assert {name for name, _ in result.action_probabilities} == {"finish", "wait"}
    assert sum(score for _, score in result.action_probabilities) == pytest.approx(1.0)
    assert cycle.learning_ledger.plan("plan-native-1") is not None


def test_native_agent_rejects_action_ontology_mismatch_before_inference():
    agent, cycle, _ = build_agent(num_actions=3)
    _, done, finish, wait = grounded_task(cycle)
    with pytest.raises(ValueError, match="action head size"):
        agent.reason(
            "Task ready", known_propositions=(Proposition("task", "state", "ready"), done),
            goals=(done,), actions=(finish, wait), plan_id="bad-plan",
            strategy_id="native-agent-v1", created_at=NOW,
        )


def test_native_agent_uses_memory_context_when_durable_memory_is_configured():
    class MemoryCycle(CognitiveCycle):
        def __init__(self):
            super().__init__(associative_memory=object())
            self.memory_called = False

        def memory_model_inputs_for_context(self, **kwargs):
            self.memory_called = True
            return {
                "memory_keys": torch.zeros(1, 2, 16),
                "memory_values": torch.ones(1, 2, 16),
                "memory_mask": torch.ones(1, 2, dtype=torch.bool),
            }

    cycle = MemoryCycle()
    tokenizer = NativeBPETokenizer.train(["memory task"], vocab_size=300)
    model = NativeCognitiveCore(
        vocab_size=max(300, tokenizer.vocab_size), width=16, depth=1,
        heads=2, max_sequence_length=32, num_actions=1,
    )
    agent = NativeCognitiveAgent(
        serving=FakeServing(model), cycle=cycle, tokenizer=tokenizer,
        ontology=ActionOntology("one-action-v1", ("finish",)),
    )
    ready = Proposition("task", "state", "ready")
    done = Proposition("task", "state", "done")
    cycle.beliefs.add(Evidence(
        "ready-proof", ready, "verified-input", 0.99, NOW, True, "signed",
    ))
    finish = ActionOperator(
        "finish", frozenset({proposition_fact(ready)}),
        frozenset({proposition_fact(done)}),
    )
    result = agent.reason(
        "memory task", known_propositions=(ready, done), goals=(done,),
        actions=(finish,), plan_id="memory-plan", strategy_id="memory-aware-v1",
        created_at=NOW, context=object(),
    )
    assert cycle.memory_called
    assert result.plan.plan.reached_goal
    assert result.memory_attention is not None
    assert len(result.memory_attention) == 2


def test_native_agent_rejects_unknown_planner_action_label():
    agent, cycle, _ = build_agent()
    _, done, finish, _ = grounded_task(cycle)
    unknown = ActionOperator(
        "unknown", frozenset({proposition_fact(Proposition("task", "state", "ready"))}),
        frozenset({proposition_fact(done)}),
    )
    with pytest.raises(ValueError, match="absent from ActionOntology"):
        agent.reason(
            "Task ready", known_propositions=(Proposition("task", "state", "ready"), done),
            goals=(done,), actions=(finish, unknown), plan_id="bad-action",
            strategy_id="native-agent-v1", created_at=NOW,
        )
