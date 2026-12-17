"""Deterministic counterfactual replay over explicit symbolic action sequences.

This engine compares hypothetical action paths from the same declared initial
state. It is not a simulator of hidden physics and never executes real actions.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Iterable, Mapping

from .symbolic import ActionOperator, WorldState


@dataclass(frozen=True)
class CounterfactualPath:
    path_id: str
    action_ids: tuple[str, ...]


@dataclass(frozen=True)
class CounterfactualOutcome:
    path_id: str
    applicable: bool
    final_state: WorldState | None
    achieved_goals: tuple[str, ...]
    missed_goals: tuple[str, ...]
    added_facts: tuple[str, ...]
    removed_facts: tuple[str, ...]
    action_cost: float | None
    utility: float | None
    failure_action_id: str | None
    missing_preconditions: tuple[str, ...]


@dataclass(frozen=True)
class CounterfactualComparison:
    baseline: CounterfactualOutcome
    alternatives: tuple[CounterfactualOutcome, ...]
    utility_deltas: tuple[tuple[str, float | None], ...]
    best_alternative_id: str | None
    best_alternative_delta: float | None
    conclusion: str


class CounterfactualEngine:
    """Replay declared action sequences and compare their explicit consequences."""

    @staticmethod
    def _number(value: float, field: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
            raise ValueError(f"{field} must be a finite number")
        return float(value)

    def _replay(self, path, initial, operators, goals, fact_utilities):
        state = initial
        total_cost = 0.0
        for action_id in path.action_ids:
            action = operators.get(action_id)
            if action is None:
                raise ValueError(f"path {path.path_id!r} references unknown action {action_id!r}")
            missing = tuple(sorted(action.preconditions - state.facts))
            if missing:
                return CounterfactualOutcome(
                    path.path_id, False, None, (), tuple(sorted(goals)),
                    (), (), None, None, action_id, missing,
                )
            state = action.apply(state)
            total_cost += action.cost
        achieved = tuple(sorted(goals & state.facts))
        missed = tuple(sorted(goals - state.facts))
        added = tuple(sorted(state.facts - initial.facts))
        removed = tuple(sorted(initial.facts - state.facts))
        utility = sum(fact_utilities.get(fact, 0.0) for fact in state.facts) - total_cost
        return CounterfactualOutcome(
            path.path_id, True, state, achieved, missed, added, removed,
            total_cost, utility, None, (),
        )

    def compare(
        self, initial: WorldState, *, baseline: CounterfactualPath,
        alternatives: Iterable[CounterfactualPath], actions: Iterable[ActionOperator],
        goals: Iterable[str] = (), fact_utilities: Mapping[str, float] | None = None,
    ) -> CounterfactualComparison:
        if not isinstance(initial, WorldState):
            raise TypeError("initial must be a WorldState")
        if not isinstance(baseline, CounterfactualPath):
            raise TypeError("baseline must be a CounterfactualPath")
        paths = tuple(alternatives)
        if not all(isinstance(item, CounterfactualPath) for item in paths):
            raise TypeError("alternatives must contain CounterfactualPath values")
        if not paths:
            raise ValueError("at least one alternative path is required")
        all_paths = (baseline, *paths)
        path_ids = [item.path_id for item in all_paths]
        if any(not isinstance(item, str) or not item.strip() for item in path_ids):
            raise ValueError("path IDs must be non-empty")
        if len(set(path_ids)) != len(path_ids):
            raise ValueError("path IDs must be unique")
        for path in all_paths:
            if not isinstance(path.action_ids, tuple) or any(
                not isinstance(item, str) or not item.strip() for item in path.action_ids
            ):
                raise ValueError("each path must contain a tuple of non-empty action IDs")
        operator_items = tuple(actions)
        if not all(isinstance(item, ActionOperator) for item in operator_items):
            raise TypeError("actions must contain ActionOperator values")
        operator_map = {item.action_id: item for item in operator_items}
        if len(operator_map) != len(operator_items):
            raise ValueError("action IDs must be unique")
        target = frozenset(goals)
        if any(not isinstance(item, str) or not item.strip() for item in target):
            raise ValueError("goals must contain non-empty strings")
        utilities = dict(fact_utilities or {})
        for fact, value in tuple(utilities.items()):
            if not isinstance(fact, str) or not fact.strip():
                raise ValueError("fact utility keys must be non-empty strings")
            utilities[fact] = self._number(value, "fact utility")
        base = self._replay(baseline, initial, operator_map, target, utilities)
        outcomes = tuple(self._replay(path, initial, operator_map, target, utilities) for path in paths)
        deltas = tuple(
            (item.path_id, item.utility - base.utility
             if item.applicable and base.applicable
             and item.utility is not None and base.utility is not None else None)
            for item in outcomes
        )
        ranked = sorted(
            ((delta, path_id) for path_id, delta in deltas if delta is not None),
            key=lambda item: (-item[0], item[1]),
        )
        best_id = ranked[0][1] if ranked else None
        best_delta = ranked[0][0] if ranked else None
        if not base.applicable:
            conclusion = "baseline_path_not_applicable"
        elif best_id is None:
            conclusion = "no_comparable_alternative"
        elif best_delta > 0:
            conclusion = "alternative_has_higher_declared_symbolic_utility"
        elif best_delta == 0:
            conclusion = "no_utility_advantage_in_declared_model"
        else:
            conclusion = "baseline_has_higher_declared_symbolic_utility"
        return CounterfactualComparison(base, outcomes, deltas, best_id, best_delta, conclusion)
