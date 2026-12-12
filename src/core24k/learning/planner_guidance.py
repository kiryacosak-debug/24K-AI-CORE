"""Use verified, context-matched outcome history to guide planner tie-breaking."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Mapping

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
            if performance.verified_count < self.min_verified_examples or performance.accuracy is None:
                priorities[action.action_id] = 0.0
            elif performance.numeric_count >= self.min_verified_examples and performance.mean_observed_value is not None:
                dispersion = performance.observed_value_stddev or 0.0
                conservative_reward = max(-1.0, min(
                    1.0, performance.mean_observed_value - 0.5 * dispersion,
                ))
                reward_score = (conservative_reward + 1.0) / 2.0
                priorities[action.action_id] = 0.5 * performance.accuracy + 0.5 * reward_score
            else:
                priorities[action.action_id] = performance.accuracy
        return priorities, counts

    def action_risk_costs(
        self,
        actions: Iterable[ActionOperator],
        *,
        context_ref: str | None = None,
    ) -> dict[str, float]:
        """Convert verified reward volatility into a conservative planning cost."""
        if context_ref is not None and (not isinstance(context_ref, str) or not context_ref.strip()):
            raise ValueError("context_ref must be a non-empty string or None")
        risks: dict[str, float] = {}
        for action in tuple(actions):
            performance = self.ledger.performance(action.action_id, context_ref=context_ref)
            if performance.numeric_count < self.min_verified_examples:
                risks[action.action_id] = 0.0
                continue
            dispersion = performance.observed_value_stddev or 0.0
            risks[action.action_id] = min(1.0, max(0.0, dispersion / 2.0))
        return risks

    def fuse_action_priorities(
        self,
        actions: Iterable[ActionOperator],
        policy_priorities: Mapping[str, float] | None = None,
        *,
        context_ref: str | None = None,
    ) -> tuple[dict[str, float], dict[str, int]]:
        """Blend neural policy scores with verified same-context outcomes.

        With sufficient verified evidence, each action receives an equal-weight
        blend of policy probability and empirical accuracy. Without evidence,
        the neural score is preserved unchanged; without a neural score, the
        evidence-derived priority is used.
        """
        operators = tuple(actions)
        policy = {} if policy_priorities is None else policy_priorities
        if not isinstance(policy, Mapping):
            raise TypeError("policy_priorities must be a mapping of action IDs to scores")
        learned, counts = self.action_priorities(operators, context_ref=context_ref)
        fused: dict[str, float] = {}
        for action in operators:
            action_id = action.action_id
            if action_id not in policy:
                fused[action_id] = learned[action_id]
                continue
            raw = policy[action_id]
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError("policy priorities must be finite non-negative numbers")
            score = float(raw)
            if not math.isfinite(score) or score < 0:
                raise ValueError("policy priorities must be finite non-negative numbers")
            if counts[action_id] >= self.min_verified_examples:
                performance = self.ledger.performance(action_id, context_ref=context_ref)
                sample_strength = counts[action_id] / (
                    counts[action_id] + self.min_verified_examples
                )
                reward_dispersion = (
                    min(1.0, max(0.0, (performance.observed_value_stddev or 0.0) / 2.0))
                    if performance.numeric_count >= self.min_verified_examples
                    else 0.0
                )
                evidence_weight = sample_strength * (1.0 - reward_dispersion)
                fused[action_id] = (
                    (1.0 - evidence_weight) * score
                    + evidence_weight * learned[action_id]
                )
            else:
                fused[action_id] = score
        return fused, counts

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
