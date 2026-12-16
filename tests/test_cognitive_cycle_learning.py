from datetime import datetime, timedelta, timezone

from core24k.cognition.beliefs import Evidence, Proposition
from core24k.cognition.cycle import CognitiveCycle
from core24k.cognition.projection import proposition_fact
from core24k.cognition.symbolic import ActionOperator

NOW = datetime(2026, 12, 12, 12, tzinfo=timezone.utc)


def _actions(start, goal):
    return (
        ActionOperator("route_a", frozenset({start}), frozenset({"via_a"})),
        ActionOperator("route_b", frozenset({start}), frozenset({"via_b"})),
        ActionOperator("finish_a", frozenset({"via_a"}), frozenset({goal})),
        ActionOperator("finish_b", frozenset({"via_b"}), frozenset({goal})),
    )


def _cycle():
    cycle = CognitiveCycle(min_verified_action_examples=2)
    start = Proposition("task", "state", "ready")
    goal = Proposition("task", "state", "complete")
    cycle.beliefs.add(Evidence(
        "ready-evidence", start, "verified", 0.99, NOW, True, "proof:ready"
    ))
    return cycle, start, goal


def _record(cycle, action, i, expected, observed, *, verified=True, context="ctx-a"):
    cycle.record_action_feedback(
        action,
        prediction_id=f"{action}-p{i}",
        outcome_id=f"{action}-o{i}",
        expected_outcome=expected,
        observed_outcome=observed,
        created_at=NOW + timedelta(seconds=i),
        observed_at=NOW + timedelta(minutes=1, seconds=i),
        source="independent-evaluator",
        verified=verified,
        provenance=f"evaluation:{action}:{i}" if verified else None,
        context_ref=context,
    )


def test_verified_action_feedback_changes_future_plan_tie_break_only():
    cycle, start, goal = _cycle()
    for i in range(3):
        _record(cycle, "route_a", i, "success", "failure")
        _record(cycle, "route_b", i, "success", "success")
        _record(cycle, "finish_a", i, "success", "success")
        _record(cycle, "finish_b", i, "success", "success")

    plan = cycle.plan(
        known_propositions=(start, goal),
        goals=(goal,),
        actions=_actions(proposition_fact(start), proposition_fact(goal)),
        context_ref="ctx-a",
    )
    assert plan.plan.reached_goal
    assert plan.plan.actions == ("route_b", "finish_b")


def test_unverified_or_other_context_feedback_never_guides_current_plan():
    cycle, start, goal = _cycle()
    for i in range(4):
        _record(cycle, "route_b", i, "success", "success", verified=False)
        _record(cycle, "route_b", i + 10, "success", "success", context="ctx-b")

    plan = cycle.plan(
        known_propositions=(start, goal),
        goals=(goal,),
        actions=_actions(proposition_fact(start), proposition_fact(goal)),
        context_ref="ctx-a",
    )
    assert plan.plan.reached_goal
    assert plan.plan.actions == ("route_a", "finish_a")


def test_plan_learning_never_changes_belief_ledger():
    cycle, start, goal = _cycle()
    before = cycle.beliefs.assess(start)
    _record(cycle, "route_a", 1, "success", "failure")
    _record(cycle, "route_a", 2, "success", "failure")
    after = cycle.beliefs.assess(start)
    assert before == after
