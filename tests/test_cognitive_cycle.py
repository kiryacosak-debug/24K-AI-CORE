from datetime import datetime, timezone

import pytest

from core24k.cognition.beliefs import Evidence, Proposition
from core24k.cognition.cycle import CognitiveCycle
from core24k.cognition.decision import DecisionCandidate
from core24k.cognition.revision import ReasoningErrorKind
from core24k.cognition.projection import proposition_fact
from core24k.cognition.symbolic import ActionOperator, WorldState

NOW = datetime(2026, 12, 12, 12, tzinfo=timezone.utc)


def test_native_cycle_decides_plans_observes_and_proposes_revision():
    cycle = CognitiveCycle()
    ready = Proposition("task", "state", "ready")
    done = Proposition("task", "state", "done")
    uncertain = Proposition("task", "owner", "unknown")
    cycle.beliefs.add(
        Evidence("ready-proof", ready, "verified-input", 0.96, NOW, True, "signed")
    )

    decision = cycle.decide((
        DecisionCandidate("supported", "Use verified task state", 0.8, (ready,)),
        DecisionCandidate("unsupported", "Assume unknown owner", 1.0, (uncertain,)),
    ))
    assert decision.selected_candidate_id == "supported"

    action = ActionOperator(
        "finish", frozenset({proposition_fact(ready)}),
        frozenset({proposition_fact(done)}),
    )
    plan = cycle.plan(
        known_propositions=(ready, done),
        goals=(done,),
        actions=(action,),
    )
    assert plan.plan.reached_goal
    assert plan.plan.actions == ("finish",)

    cycle.record_plan("plan-1", "symbolic-planner-v1", plan, created_at=NOW)
    observation = cycle.observe_plan(
        "plan-1",
        outcome_id="outcome-1",
        observed_actions=("finish",),
        final_state=WorldState(frozenset()),
        observed_at=NOW,
        source="verified-execution-monitor",
        verified=True,
        provenance="signed-trace-1",
    )
    assert not observation.goal_achieved

    proposal = cycle.propose_revision(
        "plan-1",
        proposal_id="revision-1",
        error_kind=ReasoningErrorKind.EXECUTION,
        diagnosis="The expected final state was not observed.",
        revised_conclusion="Require final-state verification before marking completion.",
        created_at=NOW,
    )
    assert proposal.supporting_evidence_ids == ("outcome-1",)
    assert cycle.revisions.status("revision-1").value == "proposed"


def test_cycle_refuses_revision_from_unverified_observation():
    cycle = CognitiveCycle()
    ready = Proposition("task", "state", "ready")
    done = Proposition("task", "state", "done")
    cycle.beliefs.add(
        Evidence("ready-proof", ready, "verified-input", 0.96, NOW, True, "signed")
    )
    plan = cycle.plan(
        known_propositions=(ready, done),
        goals=(done,),
        actions=(ActionOperator(
            "finish", frozenset({proposition_fact(ready)}),
            frozenset({proposition_fact(done)}),
        ),),
    )
    cycle.record_plan("plan-2", "planner-v1", plan, created_at=NOW)
    cycle.observe_plan(
        "plan-2", outcome_id="unverified", observed_actions=("finish",),
        final_state=WorldState(frozenset()), observed_at=NOW,
        source="untrusted", verified=False,
    )
    with pytest.raises(ValueError, match="verified plan-goal or action-sequence mismatch"):
        cycle.propose_revision(
            "plan-2", proposal_id="revision-2",
            error_kind=ReasoningErrorKind.EXECUTION,
            diagnosis="Unverified", revised_conclusion="Do not infer",
            created_at=NOW,
        )


def test_verified_observation_replans_from_actual_state_not_stale_initial_state():
    cycle = CognitiveCycle()
    ready = Proposition("task", "state", "ready")
    done = Proposition("task", "state", "done")
    safe = Proposition("task", "state", "safe")
    cycle.beliefs.add(
        Evidence("ready-proof", ready, "verified-input", 0.96, NOW, True, "signed")
    )
    original = cycle.plan(
        known_propositions=(ready, done, safe), goals=(done,),
        actions=(ActionOperator(
            "finish", frozenset({proposition_fact(ready)}),
            frozenset({proposition_fact(done)}),
        ),),
    )
    cycle.record_plan("replan-source", "planner", original, created_at=NOW, context_ref="task-ctx")
    observed_state = WorldState(frozenset({proposition_fact(safe)}))
    observation = cycle.observe_plan(
        "replan-source", outcome_id="replan-outcome",
        observed_actions=("finish",), final_state=observed_state,
        observed_at=NOW, source="signed-monitor", verified=True,
        provenance="trace-sha256",
    )
    revised = cycle.replan_after_observation(
        observation, known_goals=(done,),
        actions=(ActionOperator(
            "recover_then_finish", frozenset({proposition_fact(safe)}),
            frozenset({proposition_fact(done)}),
        ),),
    )
    assert revised.observed_state == observed_state
    assert revised.previous_actions == ("finish",)
    assert revised.result.reached_goal
    assert revised.result.actions == ("recover_then_finish",)
    assert revised.context_ref == "task-ctx"


def test_replanning_rejects_unverified_execution_state():
    cycle = CognitiveCycle()
    ready = Proposition("task", "state", "ready")
    done = Proposition("task", "state", "done")
    cycle.beliefs.add(
        Evidence("ready-proof", ready, "verified-input", 0.96, NOW, True, "signed")
    )
    plan = cycle.plan(
        known_propositions=(ready, done), goals=(done,),
        actions=(ActionOperator("finish", frozenset({proposition_fact(ready)}),
                                frozenset({proposition_fact(done)}),),),
    )
    cycle.record_plan("unverified-replan", "planner", plan, created_at=NOW)
    observation = cycle.observe_plan(
        "unverified-replan", outcome_id="unverified-state",
        observed_actions=("finish",), final_state=WorldState(frozenset()),
        observed_at=NOW, source="untrusted", verified=False,
    )
    with pytest.raises(PermissionError, match="verified observed state"):
        cycle.replan_after_observation(
            observation, known_goals=(done,), actions=(),
        )


def test_cycle_compares_multiple_routes_from_evidence_grounded_state():
    cycle = CognitiveCycle()
    ready = Proposition("task", "state", "ready")
    done = Proposition("task", "state", "done")
    cycle.beliefs.add(
        Evidence("ready-proof", ready, "verified-input", 0.96, NOW, True, "signed")
    )
    routes = cycle.compare_plans(
        known_propositions=(ready, done), goals=(done,),
        actions=(
            ActionOperator("direct", frozenset({proposition_fact(ready)}),
                           frozenset({proposition_fact(done)}), cost=4),
            ActionOperator("safe", frozenset({proposition_fact(ready)}),
                           frozenset({proposition_fact(done)}), cost=2),
        ),
        max_plans=2,
    )
    assert len(routes) == 2
    assert routes[0].plan.actions == ("safe",)
    assert routes[1].plan.actions == ("direct",)
    assert all(route.projection.included == (ready,) for route in routes)
