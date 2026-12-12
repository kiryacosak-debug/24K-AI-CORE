"""Bounded symbolic state-space reasoning; no external model or API required.

This is a reasoning substrate, not a complete intelligent agent. It provides
explicit state transitions and auditable goal-directed planning for later
integration with perception, memory, learned policies, and language modules.
"""
from __future__ import annotations

from collections import deque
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
        if self.cost <= 0:
            raise ValueError("action cost must be positive")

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


class SymbolicPlanner:
    """Deterministic breadth-first planner with explicit search bounds.

    Actions are treated as unit-cost for search ordering. Optional action
    priorities affect tie-breaking only; they never override BFS depth ordering.
    """

    def __init__(self, *, max_expansions: int = 10_000, max_depth: int = 64) -> None:
        if max_expansions < 1 or max_depth < 0:
            raise ValueError("max_expansions must be positive and max_depth non-negative")
        self.max_expansions = max_expansions
        self.max_depth = max_depth

    def plan(
        self,
        initial: WorldState,
        goals: Iterable[str],
        actions: Iterable[ActionOperator],
        *,
        action_priorities: Mapping[str, float] | None = None,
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
        operators = tuple(sorted(
            operators,
            key=lambda item: (-float(supplied_priorities.get(item.action_id, 0.0)), item.action_id),
        ))
        if initial.satisfies(target):
            return PlanResult((), True, 0, "goal_already_satisfied")

        frontier = deque([(initial, ())])
        visited = {initial.facts}
        explored = 0
        depth_limited = False

        while frontier and explored < self.max_expansions:
            state, path = frontier.popleft()
            if len(path) >= self.max_depth:
                depth_limited = True
                continue
            explored += 1
            for operator in operators:
                if not operator.applicable(state):
                    continue
                next_state = operator.apply(state)
                if next_state.facts in visited:
                    continue
                next_path = path + (operator.action_id,)
                if next_state.satisfies(target):
                    return PlanResult(next_path, True, explored, "goal_reached")
                visited.add(next_state.facts)
                frontier.append((next_state, next_path))

        if frontier and explored >= self.max_expansions:
            reason = "expansion_limit"
        elif depth_limited:
            reason = "depth_limit"
        else:
            reason = "no_plan"
        return PlanResult((), False, explored, reason)
