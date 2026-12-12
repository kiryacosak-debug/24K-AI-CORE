"""Use verified outcome history to guide planner tie-breaking."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from core24k.cognition.symbolic import (
    ActionOperator,
    PlanResult,
    SymbolicPlanner,
    WorldState,
)
from .feedback import LearningLedger


@dataclass(frozen=True)
class GuidedPlan:
    result: PlanResult
    action_priorities: tuple[tuple[str, float], ...]
    evidence_counts: tuple[tuple[str, int], ...]


class LearningGuidedPlanner:
    """Bias equal-depth plan exploration toward strategies with verified history.

    The ledger's strategy_id is matched to ActionOperator.action_id. An action
    needs min_verified_examples before its exact-match rate can influence
    ordering. This is bounded tie-breaking guidance, not policy mutation.
    """

    def __init__(
        self,
        ledger: LearningLedger,
        planner: SymbolicPlanner | None = None,
        *,
        min_verified_examples: int = 3,
    ) -> None:
        if min_verified_examples < 1:
            raise ValueError("min_verified_examples must be positive")
        self.ledger = ledger
        self.planner = planner or SymbolicPlanner()
        self.min_verified_examples = min_verified_examples

    def plan(
        self,
        initial: WorldState,
        goals: Iterable[str],
        actions: Iterable[ActionOperator],
    ) -> GuidedPlan:
        operators = tuple(actions)
        priorities: dict[str, float] = {}
        counts: dict[str, int] = {}
        for action in operators:
            performance = self.ledger.performance(action.action_id)
            counts[action.action_id] = performance.verified_count
            priorities[action.action_id] = (
                performance.accuracy
                if performance.verified_count >= self.min_verified_examples
                and performance.accuracy is not None
                else 0.0
            )
        result = self.planner.plan(
            initial, goals, operators, action_priorities=priorities
        )
        return GuidedPlan(
            result=result,
            action_priorities=tuple(sorted(priorities.items())),
            evidence_counts=tuple(sorted(counts.items())),
        )
