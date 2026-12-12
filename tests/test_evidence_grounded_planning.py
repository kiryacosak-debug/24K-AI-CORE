from datetime import datetime, timezone

from core24k.cognition.beliefs import BeliefLedger, Evidence, Proposition
from core24k.cognition.planning import EvidenceGroundedPlanner
from core24k.cognition.symbolic import ActionOperator, SymbolicPlanner

NOW = datetime(2026, 12, 12, 10, tzinfo=timezone.utc)


def prop(value):
    return Proposition("task", "state", value)


def support(ledger, proposition, evidence_id, *, confidence=0.9, supports=True):
    ledger.add(Evidence(evidence_id, proposition, "test-source", confidence, NOW, supports, "test"))


def action(action_id, preconditions, effects):
    return ActionOperator(action_id, frozenset(preconditions), frozenset(effects))


def test_supported_beliefs_seed_planner_and_produce_auditable_plan():
    ledger = BeliefLedger()
    ready, goal = prop("ready"), prop("complete")
    support(ledger, ready, "e-ready")
    planner = EvidenceGroundedPlanner()
    result = planner.plan(
        ledger,
        known_propositions=(ready, goal),
        goals=(goal,),
        actions=(action("finish", (planner_fact(ready),), (planner_fact(goal),)),),
    )
    assert result.plan.reached_goal
    assert result.plan.actions == ("finish",)
    assert result.projection.included == (ready,)
    assert result.unsupported_goal_facts == (planner_fact(goal),)


def planner_fact(proposition):
    from core24k.cognition.projection import proposition_fact
    return proposition_fact(proposition)


def test_contested_or_unknown_initial_facts_are_not_given_to_planner():
    ledger = BeliefLedger()
    ready, goal = prop("ready"), prop("complete")
    support(ledger, ready, "yes")
    support(ledger, ready, "no", supports=False)
    result = EvidenceGroundedPlanner().plan(
        ledger,
        known_propositions=(ready, goal),
        goals=(goal,),
        actions=(action("finish", (planner_fact(ready),), (planner_fact(goal),)),),
    )
    assert not result.plan.reached_goal
    assert result.plan.reason == "no_plan"
    assert result.projection.excluded[0][1].value == "contested"


def test_low_confidence_belief_is_excluded_before_planning():
    ledger = BeliefLedger()
    ready, goal = prop("ready"), prop("complete")
    support(ledger, ready, "weak", confidence=0.2)
    result = EvidenceGroundedPlanner(minimum_confidence=0.8).plan(
        ledger,
        known_propositions=(ready, goal),
        goals=(goal,),
        actions=(action("finish", (planner_fact(ready),), (planner_fact(goal),)),),
    )
    assert not result.plan.reached_goal
    assert result.projection.excluded[0][2] == "below_minimum_confidence"


def test_planning_respects_search_bounds():
    ledger = BeliefLedger()
    start, middle, goal = prop("start"), prop("middle"), prop("goal")
    support(ledger, start, "start")
    planner = EvidenceGroundedPlanner(planner=SymbolicPlanner(max_depth=1))
    result = planner.plan(
        ledger,
        known_propositions=(start, middle, goal),
        goals=(goal,),
        actions=(
            action("step-one", (planner_fact(start),), (planner_fact(middle),)),
            action("step-two", (planner_fact(middle),), (planner_fact(goal),)),
        ),
    )
    assert not result.plan.reached_goal
    assert result.plan.reason == "depth_limit"
