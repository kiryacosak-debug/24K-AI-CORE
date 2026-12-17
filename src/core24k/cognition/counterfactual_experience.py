"""Ground exact counterfactual action paths in verified execution history.

Historical matches are observational support, not causal estimates or proof that
a hypothetical path would produce the same result in a different context.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Iterable

from core24k.learning.feedback import LearningLedger, PredictionOutcome
from .counterfactual import (
    CounterfactualComparison, CounterfactualEngine, CounterfactualPath,
)
from .symbolic import ActionOperator, WorldState


@dataclass(frozen=True)
class VerifiedExperienceEvidence:
    path_id: str
    comparable_records: int
    observed_successes: int
    observed_failures: int
    distinct_sources: tuple[str, ...]
    outcome_ids: tuple[str, ...]
    context_refs: tuple[str, ...]
    confidence_label: str


@dataclass(frozen=True)
class ExperienceGroundedComparison:
    symbolic: CounterfactualComparison
    historical_evidence: tuple[VerifiedExperienceEvidence, ...]
    evidence_scope: str = "exact_action_sequence_observations_only"


class ExperienceGroundedCounterfactualEngine:
    """Attach verified exact-sequence history to deterministic symbolic replay."""

    @staticmethod
    def _plan_actions(value: str) -> tuple[str, ...] | None:
        try:
            payload = json.loads(value)
        except (TypeError, ValueError, json.JSONDecodeError):
            return None
        actions = payload.get("actions") if isinstance(payload, dict) else None
        if not isinstance(actions, list) or any(
            not isinstance(item, str) or not item.strip() for item in actions
        ):
            return None
        return tuple(actions)

    @staticmethod
    def _observed_result(
        outcome: PredictionOutcome,
    ) -> tuple[tuple[str, ...], bool] | None:
        try:
            payload = json.loads(outcome.observed_outcome)
        except (TypeError, ValueError, json.JSONDecodeError):
            return None
        if not isinstance(payload, dict):
            return None
        actions = payload.get("actions")
        achieved = payload.get("achieved")
        if (not isinstance(actions, list)
                or any(not isinstance(item, str) or not item.strip() for item in actions)
                or not isinstance(achieved, bool)):
            return None
        return tuple(actions), achieved

    def compare(
        self,
        initial: WorldState,
        *,
        baseline: CounterfactualPath,
        alternatives: Iterable[CounterfactualPath],
        actions: Iterable[ActionOperator],
        ledger: LearningLedger,
        goals: Iterable[str] = (),
        fact_utilities=None,
        context_ref: str | None = None,
    ) -> ExperienceGroundedComparison:
        if not isinstance(ledger, LearningLedger):
            raise TypeError("ledger must be a LearningLedger")
        if context_ref is not None and (
            not isinstance(context_ref, str) or not context_ref.strip()
        ):
            raise ValueError("context_ref must be a non-empty string or None")

        paths = (baseline, *tuple(alternatives))
        symbolic = CounterfactualEngine().compare(
            initial, baseline=baseline, alternatives=paths[1:],
            actions=actions, goals=goals, fact_utilities=fact_utilities,
        )
        outcomes_by_prediction = {
            item.prediction_id: item
            for item in ledger.outcomes()
            if item.verified and item.provenance and item.provenance.strip()
        }
        predictions = ledger.predictions()
        evidence = []
        for path in paths:
            records = []
            for prediction in predictions:
                if context_ref is not None and prediction.context_ref != context_ref:
                    continue
                if self._plan_actions(prediction.expected_outcome) != path.action_ids:
                    continue
                outcome = outcomes_by_prediction.get(prediction.prediction_id)
                if outcome is None:
                    continue
                observed = self._observed_result(outcome)
                if observed is None:
                    continue
                observed_actions, achieved = observed
                succeeded = achieved and observed_actions == path.action_ids
                records.append((outcome, succeeded, not succeeded, prediction.context_ref))
            sources = tuple(sorted({item[0].source for item in records}))
            evidence.append(VerifiedExperienceEvidence(
                path_id=path.path_id,
                comparable_records=len(records),
                observed_successes=sum(1 for item in records if item[1]),
                observed_failures=sum(1 for item in records if item[2]),
                distinct_sources=sources,
                outcome_ids=tuple(sorted(item[0].outcome_id for item in records)),
                context_refs=tuple(sorted({
                    item[3] for item in records if item[3] is not None
                })),
                confidence_label=(
                    "NO_COMPARABLE_EXPERIENCE" if not records
                    else "LIMITED_VERIFIED_OBSERVATIONS" if len(sources) < 2 or len(records) < 3
                    else "REPEATED_VERIFIED_OBSERVATIONS"
                ),
            ))
        return ExperienceGroundedComparison(symbolic, tuple(evidence))
