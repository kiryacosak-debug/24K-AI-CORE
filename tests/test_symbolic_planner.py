import pytest

from core24k.cognition import ActionOperator, SymbolicPlanner, WorldState


def test_planner_finds_shortest_auditable_plan():
    actions = [
        ActionOperator("unlock", frozenset({"has_key"}), frozenset({"unlocked"})),
        ActionOperator("open", frozenset({"unlocked"}), frozenset({"door_open"})),
        ActionOperator("long_route", frozenset({"has_key"}), frozenset({"door_open", "detour"})),
    ]
    result = SymbolicPlanner().plan(WorldState(frozenset({"has_key"})), {"door_open"}, actions)
    assert result.reached_goal
    assert result.actions == ("long_route",)
    assert result.reason == "goal_reached"


def test_planner_handles_already_satisfied_goal():
    result = SymbolicPlanner().plan(WorldState(frozenset({"ready"})), {"ready"}, [])
    assert result.reached_goal and result.actions == ()
    assert result.reason == "goal_already_satisfied"


def test_planner_applies_delete_effects_and_preconditions():
    actions = [
        ActionOperator("switch_on", frozenset({"power"}), frozenset({"light_on"})),
        ActionOperator("switch_off", frozenset({"light_on"}), frozenset({"power"}), frozenset({"light_on"})),
    ]
    result = SymbolicPlanner().plan(WorldState(frozenset({"power"})), {"light_on"}, actions)
    assert result.reached_goal and result.actions == ("switch_on",)


def test_planner_reports_unreachable_goal_without_fabricating_action():
    result = SymbolicPlanner().plan(WorldState(frozenset({"cold"})), {"warm"}, [])
    assert not result.reached_goal and result.actions == ()
    assert result.reason == "no_plan"


def test_planner_respects_expansion_and_depth_bounds():
    actions = [ActionOperator("step", frozenset({"a"}), frozenset({"b"}))]
    shallow = SymbolicPlanner(max_depth=0).plan(WorldState(frozenset({"a"})), {"b"}, actions)
    assert not shallow.reached_goal and shallow.reason == "depth_limit"
    bounded = SymbolicPlanner(max_expansions=1).plan(
        WorldState(frozenset({"a"})), {"c"},
        [ActionOperator("to_b", frozenset({"a"}), frozenset({"b"})),
         ActionOperator("to_c", frozenset({"b"}), frozenset({"c"}))],
    )
    assert not bounded.reached_goal
    assert bounded.reason in {"expansion_limit", "no_plan"}


def test_action_rejects_conflicting_effects_and_unsatisfied_preconditions():
    with pytest.raises(ValueError):
        ActionOperator("bad", frozenset(), frozenset({"x"}), frozenset({"x"}))
    action = ActionOperator("requires_x", frozenset({"x"}), frozenset({"y"}))
    with pytest.raises(ValueError):
        action.apply(WorldState(frozenset()))


def test_planner_rejects_duplicate_action_ids_and_invalid_bounds():
    action = ActionOperator("same", frozenset(), frozenset({"x"}))
    with pytest.raises(ValueError):
        SymbolicPlanner().plan(WorldState(frozenset()), {"x"}, [action, action])
    with pytest.raises(ValueError):
        SymbolicPlanner(max_expansions=0)



def test_planner_prefers_lower_total_cost_over_fewer_actions():
    actions = [
        ActionOperator("expensive_direct", frozenset({"start"}), frozenset({"goal"}), cost=5.0),
        ActionOperator("cheap_step_one", frozenset({"start"}), frozenset({"middle"}), cost=1.0),
        ActionOperator("cheap_step_two", frozenset({"middle"}), frozenset({"goal"}), cost=1.0),
    ]
    result = SymbolicPlanner().plan(
        WorldState(frozenset({"start"})), {"goal"}, actions,
    )
    assert result.reached_goal
    assert result.actions == ("cheap_step_one", "cheap_step_two")
    assert result.total_cost == 2.0


def test_policy_priority_breaks_equal_cost_ties_without_overriding_cost():
    actions = [
        ActionOperator("preferred_expensive", frozenset({"start"}), frozenset({"goal"}), cost=3.0),
        ActionOperator("cheap", frozenset({"start"}), frozenset({"goal"}), cost=1.0),
        ActionOperator("other_cheap", frozenset({"start"}), frozenset({"goal"}), cost=1.0),
    ]
    planner = SymbolicPlanner()
    result = planner.plan(
        WorldState(frozenset({"start"})), {"goal"}, actions,
        action_priorities={"preferred_expensive": 100.0, "other_cheap": 0.9, "cheap": 0.1},
    )
    assert result.actions == ("other_cheap",)
    assert result.total_cost == 1.0


def test_action_cost_must_be_finite_and_positive():
    with pytest.raises(ValueError, match="finite positive"):
        ActionOperator("zero", frozenset(), frozenset({"x"}), cost=0.0)
    with pytest.raises(ValueError, match="finite positive"):
        ActionOperator("nan", frozenset(), frozenset({"x"}), cost=float("nan"))


def test_verified_risk_cost_can_change_the_preferred_plan():
    actions = [
        ActionOperator("volatile_shortcut", frozenset({"start"}), frozenset({"goal"}), cost=1.0),
        ActionOperator("stable_route", frozenset({"start"}), frozenset({"safe"}), cost=1.2),
        ActionOperator("stable_finish", frozenset({"safe"}), frozenset({"goal"}), cost=0.1),
    ]
    baseline = SymbolicPlanner().plan(
        WorldState(frozenset({"start"})), {"goal"}, actions,
    )
    risk_adjusted = SymbolicPlanner().plan(
        WorldState(frozenset({"start"})), {"goal"}, actions,
        action_risk_costs={"volatile_shortcut": 0.6},
    )
    assert baseline.actions == ("volatile_shortcut",)
    assert risk_adjusted.actions == ("stable_route", "stable_finish")
    assert risk_adjusted.total_cost == pytest.approx(1.3)


def test_planner_rejects_invalid_or_unknown_risk_costs():
    action = ActionOperator("safe", frozenset(), frozenset({"goal"}))
    with pytest.raises(ValueError, match="unknown actions"):
        SymbolicPlanner().plan(WorldState(frozenset()), {"goal"}, [action],
                               action_risk_costs={"missing": 0.2})
    with pytest.raises(ValueError, match="finite non-negative"):
        SymbolicPlanner().plan(WorldState(frozenset()), {"goal"}, [action],
                               action_risk_costs={"safe": float("nan")})


def test_plan_alternatives_returns_ranked_distinct_routes():
    planner = SymbolicPlanner()
    start = WorldState(frozenset({"start"}))
    actions = (
        ActionOperator("direct", frozenset({"start"}), frozenset({"goal"}), cost=5),
        ActionOperator("detour_a", frozenset({"start"}), frozenset({"middle_a"}), cost=1),
        ActionOperator("finish_a", frozenset({"middle_a"}), frozenset({"goal"}), cost=1),
        ActionOperator("detour_b", frozenset({"start"}), frozenset({"middle_b"}), cost=2),
        ActionOperator("finish_b", frozenset({"middle_b"}), frozenset({"goal"}), cost=1),
    )
    plans = planner.plan_alternatives(start, {"goal"}, actions, max_plans=3)
    assert [plan.actions for plan in plans] == [
        ("detour_a", "finish_a"), ("detour_b", "finish_b"), ("direct",)
    ]
    assert [plan.total_cost for plan in plans] == [2.0, 3.0, 5.0]
    assert all(plan.reached_goal for plan in plans)


def test_plan_alternatives_accounts_for_verified_risk_costs():
    planner = SymbolicPlanner()
    start = WorldState(frozenset({"start"}))
    actions = (
        ActionOperator("risky_shortcut", frozenset({"start"}), frozenset({"goal"}), cost=1),
        ActionOperator("safe_route", frozenset({"start"}), frozenset({"goal"}), cost=2),
    )
    plans = planner.plan_alternatives(
        start, {"goal"}, actions, max_plans=2,
        action_risk_costs={"risky_shortcut": 3},
    )
    assert plans[0].actions == ("safe_route",)
    assert plans[0].total_cost == 2.0
    assert plans[1].actions == ("risky_shortcut",)
    assert plans[1].total_cost == 4.0


def test_plan_alternatives_enforces_search_bounds_and_count():
    planner = SymbolicPlanner(max_expansions=1)
    start = WorldState(frozenset({"start"}))
    actions = (
        ActionOperator("step_a", frozenset({"start"}), frozenset({"a"})),
        ActionOperator("step_b", frozenset({"start"}), frozenset({"b"})),
        ActionOperator("finish_a", frozenset({"a"}), frozenset({"goal"})),
        ActionOperator("finish_b", frozenset({"b"}), frozenset({"goal"})),
    )
    assert planner.plan_alternatives(start, {"goal"}, actions, max_plans=3) == ()
    with pytest.raises(ValueError, match="max_plans"):
        planner.plan_alternatives(start, {"goal"}, actions, max_plans=0)
