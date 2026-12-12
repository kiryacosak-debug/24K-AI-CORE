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
