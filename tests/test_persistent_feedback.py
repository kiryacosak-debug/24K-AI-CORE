from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
import torch

from core24k.auth.session import PrincipalContext, TenantScope
from core24k.cognition.beliefs import Evidence, Proposition
from core24k.cognition.cycle import CognitiveCycle
from core24k.cognition.projection import proposition_fact
from core24k.cognition.symbolic import ActionOperator, WorldState
from core24k.cognition.agent import NativeCognitiveAgent
from core24k.data.cognitive_experiences import ActionOntology
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.tokenization import NativeBPETokenizer
from core24k.learning.feedback import FeedbackStatus, Prediction, PredictionOutcome
from core24k.learning.persistent_feedback import SQLiteLearningLedgerStore
from core24k.profiles.access import ProfilePrincipal

NOW = datetime(2026, 12, 12, 12, tzinfo=timezone.utc)


def make_context(tenant_id):
    return PrincipalContext(
        principal=ProfilePrincipal(tenant_id), tenant=TenantScope(tenant_id),
        issuer="https://issuer.example", audience="24k-tests",
        expires_at=2_000_000_000,
    )


def test_feedback_round_trips_and_guides_reconstructed_cycle(tmp_path):
    store = SQLiteLearningLedgerStore(tmp_path / "feedback.sqlite3")
    context = make_context("tenant-a")
    cycle = CognitiveCycle.from_persistent_feedback(store, context)
    for index in range(4):
        cycle.record_action_feedback(
            "inspect", prediction_id=f"p{index}", outcome_id=f"o{index}",
            expected_outcome="safe", observed_outcome="safe",
            created_at=NOW + timedelta(seconds=index),
            observed_at=NOW + timedelta(minutes=1, seconds=index),
            source="verified-evaluation", verified=True,
            provenance=f"signed:{index}", observed_value=0.75,
            feedback_store=store, context=context,
        )
    restored = store.load(context=context)
    performance = restored.performance("inspect")
    assert performance.verified_count == 4
    assert performance.numeric_count == 4
    assert performance.mean_observed_value == pytest.approx(0.75)
    assert store.count(context=context) == (4, 4)
    assert restored.assess("p0").status is FeedbackStatus.MATCH
    restarted = CognitiveCycle.from_persistent_feedback(store, context)
    assert restarted.learning_ledger.performance("inspect").verified_count == 4


def test_feedback_store_isolates_tenants(tmp_path):
    store = SQLiteLearningLedgerStore(tmp_path / "feedback-tenants.sqlite3")
    tenant_a, tenant_b = make_context("tenant-a"), make_context("tenant-b")
    prediction = Prediction("shared-id", "inspect", "safe", NOW)
    outcome = PredictionOutcome(
        "shared-outcome", "shared-id", "safe", NOW + timedelta(minutes=1),
        "verified", True, "signed", observed_value=0.5,
    )
    store.append_feedback(prediction, outcome, context=tenant_a)
    assert store.load(context=tenant_b).predictions() == ()
    assert store.count(context=tenant_a) == (1, 1)
    assert store.count(context=tenant_b) == (0, 0)


def test_feedback_append_is_atomic_on_prediction_outcome_mismatch(tmp_path):
    store = SQLiteLearningLedgerStore(tmp_path / "feedback-atomic.sqlite3")
    context = make_context("tenant-a")
    prediction = Prediction("p1", "inspect", "safe", NOW)
    outcome = PredictionOutcome(
        "o1", "different-prediction", "safe", NOW + timedelta(minutes=1),
        "verified", True, "signed",
    )
    with pytest.raises(KeyError, match="unknown prediction_id"):
        store.append_feedback(prediction, outcome, context=context)
    assert store.count(context=context) == (0, 0)


def test_pending_predictions_can_be_persisted_before_outcome(tmp_path):
    store = SQLiteLearningLedgerStore(tmp_path / "feedback-pending.sqlite3")
    context = make_context("tenant-a")
    prediction = Prediction("p1", "inspect", "safe", NOW, "ctx")
    store.append_prediction(prediction, context=context)
    outcome = PredictionOutcome(
        "o1", "p1", "safe", NOW + timedelta(minutes=1),
        "verified", True, "signed", observed_value=0.25,
    )
    store.append_outcome(outcome, context=context)
    restored = store.load(context=context)
    assert restored.assess("p1").status is FeedbackStatus.MATCH
    assert restored.performance("inspect", context_ref="ctx").mean_observed_value == pytest.approx(0.25)


def test_duplicate_feedback_ids_are_rejected_without_overwrite(tmp_path):
    store = SQLiteLearningLedgerStore(tmp_path / "feedback-duplicates.sqlite3")
    context = make_context("tenant-a")
    prediction = Prediction("p1", "inspect", "safe", NOW)
    outcome = PredictionOutcome(
        "o1", "p1", "safe", NOW + timedelta(minutes=1),
        "verified", True, "signed",
    )
    store.append_feedback(prediction, outcome, context=context)
    with pytest.raises(ValueError, match="duplicate prediction or outcome"):
        store.append_feedback(prediction, outcome, context=context)
    assert store.count(context=context) == (1, 1)


def test_planned_action_and_observed_execution_are_persisted_separately(tmp_path):
    store = SQLiteLearningLedgerStore(tmp_path / "feedback-plan-execution.sqlite3")
    context = make_context("tenant-a")
    cycle = CognitiveCycle.from_persistent_feedback(store, context)
    ready = Proposition("task", "state", "ready")
    done = Proposition("task", "state", "done")
    cycle.beliefs.add(Evidence("ready-proof", ready, "verified", 0.99, NOW, True, "signed"))
    finish = ActionOperator(
        "finish", frozenset({proposition_fact(ready)}),
        frozenset({proposition_fact(done)}),
    )
    plan = cycle.plan(
        known_propositions=(ready, done), goals=(done,), actions=(finish,),
    )
    assert plan.plan.reached_goal and plan.plan.actions == ("finish",)
    cycle.record_plan(
        "durable-plan", "finish", plan, created_at=NOW,
        context_ref="task-1", feedback_store=store, context=context,
    )
    assert store.count(context=context) == (1, 0)
    observation = cycle.observe_plan_execution(
        "durable-plan", outcome_id="durable-outcome",
        observed_actions=("finish",),
        final_state=WorldState(frozenset({proposition_fact(ready), proposition_fact(done)})),
        observed_at=NOW + timedelta(minutes=1), source="verified-execution",
        verified=True, provenance="signed-execution", observed_value=0.6,
        feedback_store=store, context=context,
    )
    assert observation.goal_achieved is True
    # The plan-level execution trace and its action-level learning signal are
    # distinct durable records. Both must survive restart without being folded
    # into one ambiguous prediction.
    assert store.count(context=context) == (2, 2)
    restored = store.load(context=context)
    assert restored.assess("durable-plan").status is FeedbackStatus.MATCH
    assert restored.assess("durable-plan:action:finish").status is FeedbackStatus.MATCH
    assert restored.performance("finish", context_ref="task-1").mean_observed_value == pytest.approx(0.6)


def test_native_agent_persists_its_decision_prediction(tmp_path):
    store = SQLiteLearningLedgerStore(tmp_path / "feedback-agent.sqlite3")
    context = make_context("tenant-a")
    cycle = CognitiveCycle.from_persistent_feedback(store, context)
    tokenizer = NativeBPETokenizer.train(["task ready done"], vocab_size=300)
    model = NativeCognitiveCore(
        vocab_size=max(300, tokenizer.vocab_size), width=16, depth=1,
        heads=2, max_sequence_length=32, num_actions=1,
    )
    with torch.no_grad():
        model.action_outcome_confidence_head[-1].weight.zero_()
        model.action_outcome_confidence_head[-1].bias.fill_(8.0)
        model.action_outcome_uncertainty_head[-1].weight.zero_()
        model.action_outcome_uncertainty_head[-1].bias.fill_(-5.0)
    serving = SimpleNamespace(
        snapshot=lambda: SimpleNamespace(
            model=model, version=SimpleNamespace(version="native-test"),
        ),
    )
    ready = Proposition("task", "state", "ready")
    done = Proposition("task", "state", "done")
    cycle.beliefs.add(Evidence("ready-proof", ready, "verified", 0.99, NOW, True, "signed"))
    finish = ActionOperator(
        "finish", frozenset({proposition_fact(ready)}),
        frozenset({proposition_fact(done)}),
    )
    agent = NativeCognitiveAgent(
        serving=serving, cycle=cycle, tokenizer=tokenizer,
        ontology=ActionOntology("actions-v1", ("finish",)),
    )
    result = agent.reason(
        "task ready", known_propositions=(ready, done), goals=(done,),
        actions=(finish,), plan_id="agent-plan", strategy_id="finish",
        created_at=NOW, context=context, feedback_store=store,
    )
    assert result.plan_recorded is True
    assert result.selected_action_id == "finish"
    assert store.count(context=context) == (1, 0)
    assert store.load(context=context).predictions("finish")[0].prediction_id == "agent-plan"
