"""Observed plan execution feedback; records outcomes without executing actions.

A planner proposes a sequence. This observer compares an externally supplied
execution trace and final symbolic state with the requested goal, then records
a verified or unverified outcome in the append-only LearningLedger.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime

from core24k.learning.feedback import (
    FeedbackAssessment, LearningLedger, Prediction, PredictionOutcome,
)
from .planning import GroundedPlan
from .symbolic import WorldState


@dataclass(frozen=True)
class PlanObservation:
    prediction_id: str
    outcome_id: str
    expected_actions: tuple[str, ...]
    observed_actions: tuple[str, ...]
    action_sequence_match: bool
    goal_achieved: bool
    assessment: FeedbackAssessment


class PlanExecutionObserver:
    """Bridge planned goals to observed outcomes; never performs the plan."""

    def __init__(self, ledger: LearningLedger | None = None) -> None:
        self.ledger = ledger if ledger is not None else LearningLedger()
        self._plans: dict[str, tuple[GroundedPlan, str]] = {}

    def record_plan(self, plan_id: str, strategy_id: str, plan: GroundedPlan, *,
                    created_at: datetime, context_ref: str | None = None) -> Prediction:
        for name, value in (("plan_id", plan_id), ("strategy_id", strategy_id)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if not isinstance(plan, GroundedPlan) or not plan.plan.reached_goal:
            raise ValueError("only a plan that reached its declared goal can be observed")
        if plan_id in self._plans:
            raise ValueError(f"duplicate plan_id: {plan_id}")
        expected = json.dumps(
            {"goal": [item.subject + "/" + item.attribute + "/" + item.value for item in plan.requested_goals],
             "achieved": True},
            ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        )
        prediction = Prediction(plan_id, strategy_id, expected, created_at, context_ref)
        self.ledger.record_prediction(prediction)
        self._plans[plan_id] = (plan, expected)
        return prediction

    def observe(self, plan_id: str, *, outcome_id: str, observed_actions: tuple[str, ...],
                final_state: WorldState, observed_at: datetime, source: str,
                verified: bool = False, provenance: str | None = None) -> PlanObservation:
        if plan_id not in self._plans:
            raise KeyError(f"unknown plan_id: {plan_id}")
        if not isinstance(observed_actions, tuple) or any(
            not isinstance(item, str) or not item.strip() for item in observed_actions
        ):
            raise ValueError("observed_actions must be a tuple of non-empty action IDs")
        if not isinstance(final_state, WorldState):
            raise TypeError("final_state must be a WorldState")
        plan, _ = self._plans[plan_id]
        goal_facts = tuple(
            json.dumps([item.subject, item.attribute, item.value], ensure_ascii=False, separators=(",", ":"))
            for item in plan.requested_goals
        )
        achieved = final_state.satisfies(goal_facts)
        observed = json.dumps(
            {"goal": [item.subject + "/" + item.attribute + "/" + item.value for item in plan.requested_goals],
             "achieved": achieved},
            ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        )
        outcome = PredictionOutcome(
            outcome_id=outcome_id, prediction_id=plan_id, observed_outcome=observed,
            observed_at=observed_at, source=source, verified=verified, provenance=provenance,
        )
        self.ledger.record_outcome(outcome)
        assessment = self.ledger.assess(plan_id)
        return PlanObservation(
            prediction_id=plan_id, outcome_id=outcome_id,
            expected_actions=plan.plan.actions, observed_actions=observed_actions,
            action_sequence_match=observed_actions == plan.plan.actions,
            goal_achieved=achieved, assessment=assessment,
        )

    def validate_observation(self, observation: PlanObservation) -> FeedbackAssessment:
        """Reconcile a supplied observation with this observer's canonical plan and ledger.

        PlanObservation is a public immutable data object, not a proof token.
        This check prevents callers from fabricating plan IDs, action traces,
        or outcome IDs and presenting them as observed execution.
        """
        if not isinstance(observation, PlanObservation):
            raise TypeError("observation must be a PlanObservation")
        stored = self._plans.get(observation.prediction_id)
        if stored is None:
            raise KeyError("observation references an unknown recorded plan")
        plan, _ = stored
        if observation.expected_actions != plan.plan.actions:
            raise PermissionError("observation expected actions differ from the recorded plan")
        assessment = self.ledger.assess(observation.prediction_id)
        if assessment.outcome is None or assessment.outcome.outcome_id != observation.outcome_id:
            raise PermissionError("observation outcome does not match the canonical ledger outcome")
        canonical = self.observe_state_from_assessment(observation, plan, assessment)
        if observation.goal_achieved != canonical:
            raise PermissionError("observation goal result differs from the canonical outcome")
        if observation.action_sequence_match != (observation.observed_actions == plan.plan.actions):
            raise PermissionError("observation action-match flag is inconsistent")
        return assessment

    @staticmethod
    def observe_state_from_assessment(observation: PlanObservation, plan: GroundedPlan,
                                      assessment: FeedbackAssessment) -> bool:
        # The canonical outcome string is produced by observe() from the final
        # state and the recorded requested goals; parse only that exact schema.
        try:
            payload = json.loads(assessment.outcome.observed_outcome)
            expected_goal = [
                item.subject + "/" + item.attribute + "/" + item.value
                for item in plan.requested_goals
            ]
            return payload == {"achieved": bool(payload["achieved"]), "goal": expected_goal} and payload["achieved"] is True
        except (TypeError, KeyError, ValueError, json.JSONDecodeError):
            raise PermissionError("canonical outcome payload is malformed") from None

    def propose_revision(self, plan_id: str, revisions, *, proposal_id: str, error_kind,
                        diagnosis: str, revised_conclusion: str, created_at: datetime,
                        supporting_evidence_ids: tuple[str, ...] = (),
                        contradicting_evidence_ids: tuple[str, ...] = ()):
        from .revision import ReasoningRevisionLedger
        if not isinstance(revisions, ReasoningRevisionLedger):
            raise TypeError("revisions must be a ReasoningRevisionLedger")
        assessment = self.ledger.assess(plan_id)
        if assessment.status.value != "mismatch" or assessment.outcome is None:
            raise ValueError("revision requires a verified plan-goal mismatch")
        if not assessment.outcome.verified or not assessment.outcome.provenance:
            raise ValueError("revision requires a verified outcome with provenance")
        if not isinstance(supporting_evidence_ids, tuple):
            raise ValueError("supporting_evidence_ids must be a tuple")
        evidence = tuple(dict.fromkeys((*supporting_evidence_ids, assessment.outcome.outcome_id)))
        return revisions.propose(
            self.ledger, proposal_id=proposal_id, prediction_id=plan_id,
            error_kind=error_kind, diagnosis=diagnosis, revised_conclusion=revised_conclusion,
            supporting_evidence_ids=evidence, contradicting_evidence_ids=contradicting_evidence_ids,
            created_at=created_at,
        )
