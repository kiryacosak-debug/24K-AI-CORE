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


def test_observer_records_verified_success_only_when_goal_and_exact_trace_match():
    plan, goal = build_plan()
    observer = PlanExecutionObserver()
    observer.record_plan("p1", "planner-v1", plan, created_at=NOW)
    observation = observer.observe(
        "p1", outcome_id="o1", observed_actions=("complete-task",),
        final_state=WorldState(frozenset({proposition_fact(goal)})),
        observed_at=NOW, source="execution-monitor", verified=True, provenance="signed-run-1",
    )
    assert observation.goal_achieved
    assert observation.action_sequence_match
    assert observation.assessment.status is FeedbackStatus.MATCH


def test_goal_achieved_by_alternative_actions_is_a_verified_mismatch():
    plan, goal = build_plan()
    observer = PlanExecutionObserver()
    observer.record_plan("p1-alt", "planner-v1", plan, created_at=NOW)
    observation = observer.observe(
        "p1-alt", outcome_id="o1-alt", observed_actions=("manual-completion",),
        final_state=WorldState(frozenset({proposition_fact(goal)})),
        observed_at=NOW, source="execution-monitor", verified=True, provenance="signed-run-alt",
    )
    assert observation.goal_achieved
    assert not observation.action_sequence_match
    assert observation.assessment.status is FeedbackStatus.MISMATCH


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


def test_verified_failed_plan_can_create_explicit_revision_proposal():
    from core24k.cognition.revision import ReasoningErrorKind, ReasoningRevisionLedger

    plan, _ = build_plan()
    observer = PlanExecutionObserver()
    observer.record_plan("p6", "planner-v1", plan, created_at=NOW)
    observer.observe(
        "p6", outcome_id="o6", observed_actions=("complete-task",),
        final_state=WorldState(frozenset()), observed_at=NOW,
        source="execution-monitor", verified=True, provenance="signed-trace-6",
    )
    revisions = ReasoningRevisionLedger()
    proposal = observer.propose_revision(
        "p6", revisions, proposal_id="r6",
        error_kind=ReasoningErrorKind.EXECUTION,
        diagnosis="The observed execution did not establish the requested goal.",
        revised_conclusion="Verify the final state before reporting task completion.",
        created_at=NOW,
    )
    assert proposal.supporting_evidence_ids == ("o6",)
    assert proposal.prior_conclusion != proposal.observed_outcome


def test_unverified_or_successful_plan_cannot_create_revision_proposal():
    from core24k.cognition.revision import ReasoningRevisionLedger

    plan, goal = build_plan()
    observer = PlanExecutionObserver()
    observer.record_plan("p7", "planner-v1", plan, created_at=NOW)
    observer.observe(
        "p7", outcome_id="o7", observed_actions=("complete-task",),
        final_state=WorldState(frozenset({proposition_fact(goal)})),
        observed_at=NOW, source="monitor", verified=True, provenance="signed-7",
    )
    with pytest.raises(ValueError, match="verified plan-goal or action-sequence mismatch"):
        observer.propose_revision(
            "p7", ReasoningRevisionLedger(), proposal_id="r7",
            error_kind="execution", diagnosis="x", revised_conclusion="y",
            created_at=NOW,
        )

    observer2 = PlanExecutionObserver()
    observer2.record_plan("p8", "planner-v1", plan, created_at=NOW)
    observer2.observe(
        "p8", outcome_id="o8", observed_actions=("complete-task",),
        final_state=WorldState(frozenset()), observed_at=NOW,
        source="unverified-monitor",
    )
    with pytest.raises(ValueError, match="verified plan-goal or action-sequence mismatch"):
        observer2.propose_revision(
            "p8", ReasoningRevisionLedger(), proposal_id="r8",
            error_kind="execution", diagnosis="x", revised_conclusion="y",
            created_at=NOW,
        )


def test_observation_trace_cannot_be_forged_after_ledger_recording():
    from dataclasses import replace
    plan, goal = build_plan()
    observer = PlanExecutionObserver()
    observer.record_plan("p9", "planner-v1", plan, created_at=NOW)
    observation = observer.observe(
        "p9", outcome_id="o9", observed_actions=("manual-completion",),
        final_state=WorldState(frozenset({proposition_fact(goal)})),
        observed_at=NOW, source="monitor", verified=True, provenance="signed-9",
    )
    forged = replace(observation, observed_actions=("complete-task",), action_sequence_match=True)
    with pytest.raises(PermissionError, match="canonical recorded execution trace"):
        observer.validate_observation(forged)

def test_feedback_contract_ignores_additional_observation_audit_fields():
    from core24k.learning.feedback import LearningLedger, Prediction, PredictionOutcome
    ledger = LearningLedger()
    expected = '{"achieved":true,"actions":["complete-task"]}'
    ledger.record_prediction(Prediction("contract-1", "strategy", expected, NOW))
    ledger.record_outcome(PredictionOutcome(
        "outcome-1", "contract-1",
        '{"achieved":true,"actions":["complete-task"],"final_state":["task/done"]}',
        NOW, "monitor", True, "signed-trace",
    ))
    assert ledger.assess("contract-1").status is FeedbackStatus.MATCH


def test_feedback_contract_still_detects_changed_action_or_goal():
    from core24k.learning.feedback import LearningLedger, Prediction, PredictionOutcome
    ledger = LearningLedger()
    ledger.record_prediction(Prediction(
        "contract-2", "strategy",
        '{"achieved":true,"actions":["complete-task"]}', NOW,
    ))
    ledger.record_outcome(PredictionOutcome(
        "outcome-2", "contract-2",
        '{"achieved":true,"actions":["manual-completion"],"final_state":["task/done"]}',
        NOW, "monitor", True, "signed-trace",
    ))
    assert ledger.assess("contract-2").status is FeedbackStatus.MISMATCH

def test_verified_execution_records_context_scoped_per_action_learning():
    plan, goal = build_plan()
    observer = PlanExecutionObserver()
    from core24k.cognition.cycle import CognitiveCycle
    cycle = CognitiveCycle(observer=observer)
    cycle.record_plan("action-learn-1", "planner-v1", plan, created_at=NOW,
                      context_ref="tenant-a:model-x")
    observation = cycle.observe_plan_execution(
        "action-learn-1", outcome_id="action-outcome-1",
        observed_actions=("complete-task",),
        final_state=WorldState(frozenset({proposition_fact(goal)})),
        observed_at=NOW, source="execution-monitor",
        verified=True, provenance="signed-action-trace",
    )
    performance = cycle.learning_planner.ledger.performance(
        "complete-task", context_ref="tenant-a:model-x",
    )
    assert observation.assessment.status is FeedbackStatus.MATCH
    assert performance.verified_count == 1
    assert performance.accuracy == 1.0


def test_verified_action_failure_becomes_negative_action_experience():
    plan, _ = build_plan()
    from core24k.cognition.cycle import CognitiveCycle
    cycle = CognitiveCycle()
    cycle.record_plan("action-learn-2", "planner-v1", plan, created_at=NOW,
                      context_ref="tenant-a:model-x")
    cycle.observe_plan_execution(
        "action-learn-2", outcome_id="action-outcome-2",
        observed_actions=("complete-task",),
        final_state=WorldState(frozenset()),
        observed_at=NOW, source="execution-monitor",
        verified=True, provenance="signed-action-trace",
    )
    performance = cycle.learning_planner.ledger.performance(
        "complete-task", context_ref="tenant-a:model-x",
    )
    assert performance.verified_count == 1
    assert performance.accuracy == 0.0
    assert performance.mean_observed_value == -1.0
