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
