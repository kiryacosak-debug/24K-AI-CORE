"""Use verified, context-matched outcome history to guide planner tie-breaking."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from core24k.cognition.symbolic import ActionOperator, PlanResult, SymbolicPlanner, WorldState
from .feedback import LearningLedger


@dataclass(frozen=True)
class GuidedPlan:
    result: PlanResult
    action_priorities: tuple[tuple[str, float], ...]
    evidence_counts: tuple[tuple[str, int], ...]
    context_ref: str | None = None


class LearningGuidedPlanner:
    """Use only verified experience from the exact requested context; never fall back globally."""

    def __init__(
        self,
        ledger: LearningLedger,
        planner: SymbolicPlanner | None = None,
        *,
        min_verified_examples: int = 3,
    ):
        if not isinstance(ledger, LearningLedger):
            raise TypeError("ledger must be a LearningLedger")
        if isinstance(min_verified_examples, bool) or not isinstance(min_verified_examples, int) or min_verified_examples < 1:
            raise ValueError("min_verified_examples must be a positive integer")
        self.ledger = ledger
        self.planner = planner or SymbolicPlanner()
        self.min_verified_examples = min_verified_examples

    def action_priorities(
        self,
        actions: Iterable[ActionOperator],
        *,
        context_ref: str | None = None,
    ) -> tuple[dict[str, float], dict[str, int]]:
        if context_ref is not None and (not isinstance(context_ref, str) or not context_ref.strip()):
            raise ValueError("context_ref must be a non-empty string or None")
        priorities: dict[str, float] = {}
        counts: dict[str, int] = {}
        for action in tuple(actions):
            performance = self.ledger.performance(action.action_id, context_ref=context_ref)
            counts[action.action_id] = performance.verified_count
            priorities[action.action_id] = (
                performance.accuracy
                if performance.verified_count >= self.min_verified_examples
                and performance.accuracy is not None
                else 0.0
            )
        return priorities, counts

    def plan(
        self,
        initial: WorldState,
        goals: Iterable[str],
        actions: Iterable[ActionOperator],
        *,
        context_ref: str | None = None,
    ) -> GuidedPlan:
        operators = tuple(actions)
        priorities, counts = self.action_priorities(operators, context_ref=context_ref)
        result = self.planner.plan(
            initial, goals, operators, action_priorities=priorities
        )
        return GuidedPlan(
            result,
            tuple(sorted(priorities.items())),
            tuple(sorted(counts.items())),
            context_ref,
        )
