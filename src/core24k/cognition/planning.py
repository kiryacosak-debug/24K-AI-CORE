"""Evidence-grounded orchestration of belief projection and symbolic planning.

Only uncontested, sufficiently supported propositions enter the planner state.
The planner itself remains deterministic and bounded; this module does not
execute actions or claim that a proposed plan has been carried out.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from .beliefs import BeliefLedger, Proposition
from .projection import BeliefProjection, project_supported_beliefs, proposition_fact
from .symbolic import ActionOperator, PlanResult, SymbolicPlanner


@dataclass(frozen=True)
class GroundedPlan:
    projection: BeliefProjection
    plan: PlanResult
    requested_goals: tuple[Proposition, ...]
    unsupported_goal_facts: tuple[str, ...]


class EvidenceGroundedPlanner:
    """Connect provenance-aware belief assessment to bounded symbolic planning."""

    def __init__(
        self,
        *,
        planner: SymbolicPlanner | None = None,
        minimum_confidence: float = 0.0,
    ) -> None:
        if isinstance(minimum_confidence, bool) or not isinstance(minimum_confidence, (int, float)):
            raise ValueError("minimum_confidence must be between 0 and 1")
        if not 0.0 <= float(minimum_confidence) <= 1.0:
            raise ValueError("minimum_confidence must be between 0 and 1")
        self.planner = planner if planner is not None else SymbolicPlanner()
        self.minimum_confidence = float(minimum_confidence)

    def plan(
        self,
        beliefs: BeliefLedger,
        *,
        known_propositions: Iterable[Proposition],
        goals: Iterable[Proposition],
        actions: Iterable[ActionOperator],
        action_priorities: Mapping[str, float] | None = None,
    ) -> GroundedPlan:
        if not isinstance(beliefs, BeliefLedger):
            raise TypeError("beliefs must be a BeliefLedger")
        known = tuple(dict.fromkeys(known_propositions))
        targets = tuple(dict.fromkeys(goals))
        if not all(isinstance(item, Proposition) for item in known + targets):
            raise TypeError("known_propositions and goals must contain Proposition values")
        if not targets:
            raise ValueError("at least one goal proposition is required")

        projection = project_supported_beliefs(
            beliefs, known, minimum_confidence=self.minimum_confidence,
        )
        supported = set(projection.included)
        unsupported_goals = tuple(
            proposition_fact(item) for item in targets if item not in supported
        )
        # Goals need not already be true, but they must be explicit, known
        # propositions in the planning vocabulary. They are never inferred.
        known_set = set(known)
        unknown_goals = [item for item in targets if item not in known_set]
        if unknown_goals:
            raise ValueError("every goal must be declared in known_propositions")

        plan = self.planner.plan(
            projection.state,
            (proposition_fact(item) for item in targets),
            tuple(actions),
            action_priorities=action_priorities,
        )
        if unsupported_goals and plan.reached_goal:
            raise RuntimeError("planner reached a goal absent from the declared goal vocabulary")
        return GroundedPlan(projection, plan, targets, unsupported_goals)
