from datetime import datetime, timezone

import pytest

from core24k.cognition.beliefs import BeliefLedger, Evidence, Proposition
from core24k.cognition.planning import EvidenceGroundedPlanner
from core24k.cognition.plan_feedback import PlanExecutionObserver
from core24k.cognition.projection import proposition_fact
from core24k.cognition.symbolic import ActionOperator, WorldState
from core24k.learning.feedback import FeedbackStatus

NOW = datetime(2026, 12, 12, 12, tzinfo=timezone.utc)


def build_plan():
    ledger = BeliefLedger()
    ready = Proposition("task", "state", "ready")
    done = Proposition("task", "state", "done")
    ledger.add(Evidence("ready-evidence", ready, "test", 0.95, NOW, True, "fixture"))
    action = ActionOperator("complete-task", frozenset({proposition_fact(ready)}),
                            frozenset({proposition_fact(done)}))
    plan = EvidenceGroundedPlanner().plan(
        ledger, known_propositions=(ready, done), goals=(done,), actions=(action,)
    )
    return plan, done


def test_observer_records_verified_success_even_if_execution_uses_alternative_actions():
    plan, goal = build_plan()
    observer = PlanExecutionObserver()
    observer.record_plan("p1", "planner-v1", plan, created_at=NOW)
    observation = observer.observe(
        "p1", outcome_id="o1", observed_actions=("manual-completion",),
        final_state=WorldState(frozenset({proposition_fact(goal)})),
        observed_at=NOW, source="execution-monitor", verified=True, provenance="signed-run-1",
    )
    assert observation.goal_achieved
    assert not observation.action_sequence_match
    assert observation.assessment.status is FeedbackStatus.MATCH


def test_observer_records_verified_failure_for_unachieved_goal():
    plan, _ = build_plan()
    observer = PlanExecutionObserver()
    observer.record_plan("p2", "planner-v1", plan, created_at=NOW)
    observation = observer.observe(
        "p2", outcome_id="o2", observed_actions=("complete-task",),
        final_state=WorldState(frozenset()), observed_at=NOW,
        source="execution-monitor", verified=True, provenance="signed-run-2",
    )
    assert not observation.goal_achieved
    assert observation.assessment.status is FeedbackStatus.MISMATCH


def test_unverified_observation_does_not_count_as_learning_signal():
    plan, goal = build_plan()
    observer = PlanExecutionObserver()
    observer.record_plan("p3", "planner-v1", plan, created_at=NOW)
    result = observer.observe(
        "p3", outcome_id="o3", observed_actions=("complete-task",),
        final_state=WorldState(frozenset({proposition_fact(goal)})),
        observed_at=NOW, source="untrusted-client",
    )
    assert result.assessment.status is FeedbackStatus.UNVERIFIED
    assert observer.ledger.performance("planner-v1").verified_count == 0


def test_observer_rejects_plan_that_did_not_reach_a_goal():
    plan, _ = build_plan()
    from dataclasses import replace
    invalid = replace(plan, plan=replace(plan.plan, reached_goal=False))
    with pytest.raises(ValueError, match="reached its declared goal"):
        PlanExecutionObserver().record_plan("bad", "planner", invalid, created_at=NOW)


def test_one_plan_cannot_receive_multiple_canonical_outcomes():
    plan, goal = build_plan()
    observer = PlanExecutionObserver()
    observer.record_plan("p4", "planner-v1", plan, created_at=NOW)
    kwargs = dict(observed_actions=("complete-task",),
                  final_state=WorldState(frozenset({proposition_fact(goal)})),
                  observed_at=NOW, source="monitor", verified=True, provenance="trace")
    observer.observe("p4", outcome_id="o4", **kwargs)
    with pytest.raises(ValueError, match="one canonical outcome"):
        observer.observe("p4", outcome_id="o5", **kwargs)
