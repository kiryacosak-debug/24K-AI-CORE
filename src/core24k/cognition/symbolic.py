"""Bounded symbolic state-space reasoning; no external model or API required.

This is a reasoning substrate, not a complete intelligent agent. It provides
explicit state transitions and auditable goal-directed planning for later
integration with perception, memory, learned policies, and language modules.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass
from math import isfinite
from typing import Iterable, Mapping


def _facts(values: Iterable[str], field: str) -> frozenset[str]:
    result = frozenset(values)
    if any(not isinstance(value, str) or not value.strip() for value in result):
        raise ValueError(f"{field} must contain non-empty strings")
    return result


@dataclass(frozen=True)
class WorldState:
    """A fully explicit symbolic snapshot of what the system currently believes."""

    facts: frozenset[str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "facts", _facts(self.facts, "facts"))

    def satisfies(self, goals: Iterable[str]) -> bool:
        return _facts(goals, "goals").issubset(self.facts)


@dataclass(frozen=True)
class ActionOperator:
    """A deterministic action with STRIPS-style preconditions and effects."""

    action_id: str
    preconditions: frozenset[str]
    add_effects: frozenset[str]
    delete_effects: frozenset[str] = frozenset()
    cost: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.action_id, str) or not self.action_id.strip():
            raise ValueError("action_id is required")
        for name in ("preconditions", "add_effects", "delete_effects"):
            object.__setattr__(self, name, _facts(getattr(self, name), name))
        if self.add_effects & self.delete_effects:
            raise ValueError("an action cannot add and delete the same fact")
        if isinstance(self.cost, bool) or not isinstance(self.cost, (int, float)) or not isfinite(self.cost) or self.cost <= 0:
            raise ValueError("action cost must be a finite positive number")
        object.__setattr__(self, "cost", float(self.cost))

    def applicable(self, state: WorldState) -> bool:
        return self.preconditions.issubset(state.facts)

    def apply(self, state: WorldState) -> WorldState:
        if not self.applicable(state):
            raise ValueError(f"action {self.action_id!r} preconditions are not satisfied")
        return WorldState((state.facts - self.delete_effects) | self.add_effects)


@dataclass(frozen=True)
class PlanResult:
    """Auditable outcome; an empty plan can mean goal already satisfied or failure."""

    actions: tuple[str, ...]
    reached_goal: bool
    explored_states: int
    reason: str
    total_cost: float = 0.0


class SymbolicPlanner:
    """Deterministic bounded uniform-cost planner.

    Positive operator costs determine the primary objective. Learned action
    priorities break equal-cost ties only; they can never make an expensive
    plan outrank a cheaper one.
    """

    def __init__(self, *, max_expansions: int = 10_000, max_depth: int = 64) -> None:
        if max_expansions < 1 or max_depth < 0:
            raise ValueError("max_expansions must be positive and max_depth non-negative")
        self.max_expansions = max_expansions
        self.max_depth = max_depth

    def plan_alternatives(
        self,
        initial: WorldState,
        goals: Iterable[str],
        actions: Iterable[ActionOperator],
        *,
        max_plans: int = 3,
        action_priorities: Mapping[str, float] | None = None,
        action_risk_costs: Mapping[str, float] | None = None,
        action_forecast_costs: Mapping[str, float] | None = None,
    ) -> tuple[PlanResult, ...]:
        """Explore bounded, distinct future routes and rank reached goals.

        Each route is a simple state path (no repeated world state). This keeps
        hypothetical search finite while preserving genuinely different action
        sequences that reach the same goal. Costs and evidence-derived risk are
        accumulated at every step; priorities only break equal-cost ties.
        """
        if isinstance(max_plans, bool) or not isinstance(max_plans, int) or max_plans < 1:
            raise ValueError("max_plans must be a positive integer")
        target = _facts(goals, "goals")
        operators = tuple(actions)
        ids = [item.action_id for item in operators]
        if len(ids) != len(set(ids)):
            raise ValueError("action_id values must be unique")
        priorities = dict(action_priorities or {})
        risks = dict(action_risk_costs or {})
        forecasts = dict(action_forecast_costs or {})
        if set(priorities) - set(ids) or set(risks) - set(ids) or set(forecasts) - set(ids):
            raise ValueError("planning guidance references unknown actions")
        for value in priorities.values():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
                raise ValueError("action priorities must be finite numbers")
        for value in risks.values():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
                raise ValueError("action risk costs must be finite non-negative numbers")
        for value in forecasts.values():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
                raise ValueError("action forecast costs must be finite non-negative numbers")
        operators = tuple(sorted(operators, key=lambda item: item.action_id))
        if initial.satisfies(target):
            return (PlanResult((), True, 0, "goal_already_satisfied", 0.0),)

        counter = 0
        # A path carries its own visited-state set: alternative routes are not
        # discarded merely because they converge on an already explored state.
        frontier = [(0.0, 0.0, 0, (), counter, initial, frozenset({initial.facts}))]
        explored = 0
        results: list[PlanResult] = []
        # In a monotonic STRIPS problem (no delete effects), a cheaper state
        # containing fewer facts dominates a more expensive superset: every
        # action applicable to the superset is also applicable to the subset.
        # Keep incomparable route states so genuinely different alternatives
        # (for example, two distinct branches) remain available.
        monotonic = all(not operator.delete_effects for operator in operators)
        labels: list[tuple[frozenset[str], float]] = []
        while frontier and explored < self.max_expansions and len(results) < max_plans:
            cost, neg_priority, depth, path, _, state, visited = heapq.heappop(frontier)
            if monotonic and depth > 0 and any(
                (facts < state.facts or (facts == state.facts and known_cost < cost)) and known_cost <= cost
                for facts, known_cost in labels
            ):
                continue
            if state.satisfies(target):
                results.append(PlanResult(path, True, explored, "goal_reached", cost))
                continue
            if depth >= self.max_depth:
                continue
            explored += 1
            for operator in operators:
                if not operator.applicable(state):
                    continue
                next_state = operator.apply(state)
                if next_state.facts in visited:
                    continue
                next_cost = (cost + operator.cost
                             + float(risks.get(operator.action_id, 0.0))
                             + float(forecasts.get(operator.action_id, 0.0)))
                next_priority = neg_priority - float(priorities.get(operator.action_id, 0.0))
                if monotonic and depth + 1 > 1 and any(
                    facts.issubset(next_state.facts) and known_cost <= next_cost
                    for facts, known_cost in labels
                ):
                    continue
                if monotonic and depth + 1 > 1:
                    labels = [
                        (facts, known_cost) for facts, known_cost in labels
                        if not (next_state.facts.issubset(facts) and next_cost <= known_cost)
                    ]
                    labels.append((next_state.facts, next_cost))
                counter += 1
                heapq.heappush(frontier, (
                    next_cost, next_priority, depth + 1,
                    path + (operator.action_id,), counter, next_state,
                    visited | {next_state.facts},
                ))
        return tuple(results)

    def plan(
        self,
        initial: WorldState,
        goals: Iterable[str],
        actions: Iterable[ActionOperator],
        *,
        action_priorities: Mapping[str, float] | None = None,
        action_risk_costs: Mapping[str, float] | None = None,
    ) -> PlanResult:
        target = _facts(goals, "goals")
        supplied_priorities = dict(action_priorities or {})
        if any(not isinstance(key, str) or not key.strip() for key in supplied_priorities):
            raise ValueError("action priority keys must be non-empty action IDs")
        for value in supplied_priorities.values():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
                raise ValueError("action priorities must be finite numbers")
        operators = tuple(actions)
        ids = [item.action_id for item in operators]
        if len(ids) != len(set(ids)):
            raise ValueError("action_id values must be unique")
        unknown = set(supplied_priorities) - set(ids)
        if unknown:
            raise ValueError(f"priorities reference unknown actions: {sorted(unknown)}")
        supplied_risks = dict(action_risk_costs or {})
        if any(not isinstance(key, str) or not key.strip() for key in supplied_risks):
            raise ValueError("action risk keys must be non-empty action IDs")
        if set(supplied_risks) - set(ids):
            raise ValueError("action risk costs reference unknown actions")
        for value in supplied_risks.values():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
                raise ValueError("action risk costs must be finite non-negative numbers")
        operators = tuple(sorted(operators, key=lambda item: item.action_id))
        if initial.satisfies(target):
            return PlanResult((), True, 0, "goal_already_satisfied", 0.0)

        # Heap order: lowest accumulated cost, then strongest accumulated
        # policy preference, then deterministic path/counter ordering.
        counter = 0
        frontier = [(0.0, 0.0, 0, (), counter, initial)]
        best: dict[frozenset[str], tuple[float, float]] = {
            initial.facts: (0.0, 0.0)
        }
        explored = 0
        depth_limited = False

        while frontier and explored < self.max_expansions:
            total_cost, negative_priority, depth, path, _, state = heapq.heappop(frontier)
            current_score = (total_cost, negative_priority)
            if current_score != best.get(state.facts):
                continue
            if state.satisfies(target):
                return PlanResult(path, True, explored, "goal_reached", total_cost)
            if depth >= self.max_depth:
                depth_limited = True
                continue
            explored += 1
            for operator in operators:
                if not operator.applicable(state):
                    continue
                next_state = operator.apply(state)
                next_cost = total_cost + operator.cost + float(supplied_risks.get(operator.action_id, 0.0))
                next_priority = negative_priority - float(
                    supplied_priorities.get(operator.action_id, 0.0)
                )
                candidate_score = (next_cost, next_priority)
                previous = best.get(next_state.facts)
                if previous is not None and candidate_score >= previous:
                    continue
                best[next_state.facts] = candidate_score
                counter += 1
                heapq.heappush(
                    frontier,
                    (
                        next_cost, next_priority, depth + 1,
                        path + (operator.action_id,), counter, next_state,
                    ),
                )

        if frontier and explored >= self.max_expansions:
            reason = "expansion_limit"
        elif depth_limited:
            reason = "depth_limit"
        else:
            reason = "no_plan"
        return PlanResult((), False, explored, reason, 0.0)
