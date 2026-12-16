"""Observed plan execution feedback; records outcomes without executing actions.

A planner proposes a sequence. This observer compares an externally supplied
execution trace and final symbolic state with both the requested goal and the
planned action sequence, then records a verified or unverified outcome.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime

from core24k.learning.feedback import (
    FeedbackAssessment, FeedbackStatus, LearningLedger, Prediction, PredictionOutcome,
)
from core24k.cognition.beliefs import Proposition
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
    final_state: WorldState


@dataclass(frozen=True)
class _RecordedPlanResult:
    actions: tuple[str, ...]


@dataclass(frozen=True)
class _RecordedGroundedPlan:
    requested_goals: tuple[Proposition, ...]
    plan: _RecordedPlanResult


class PlanExecutionObserver:
    """Bridge planned goals to observed outcomes; never performs the plan."""

    def __init__(self, ledger: LearningLedger | None = None) -> None:
        self.ledger = ledger if ledger is not None else LearningLedger()
        self._plans: dict[str, tuple[GroundedPlan | _RecordedGroundedPlan, str]] = {}
        # Rehydrate unfinished plans from the durable prediction ledger. This
        # allows a worker restart to reconcile an execution completed later.
        for prediction in self.ledger.predictions():
            if self.ledger.assess(prediction.prediction_id).status is not FeedbackStatus.PENDING:
                continue
            try:
                payload = json.loads(prediction.expected_outcome)
                actions = payload["actions"]
                if "goal_items" in payload:
                    goals = tuple(Proposition(**item) for item in payload["goal_items"])
                else:
                    # Legacy records encoded each goal as subject/attribute/value.
                    goals = tuple(
                        Proposition(*item.split("/", 2))
                        for item in payload["goal"]
                    )
                if (payload.get("achieved") is not True or not actions
                        or not all(isinstance(item, str) and item for item in actions)
                        or not goals):
                    continue
                restored = _RecordedGroundedPlan(
                    requested_goals=goals,
                    plan=_RecordedPlanResult(tuple(actions)),
                )
                self._plans[prediction.prediction_id] = (restored, prediction.expected_outcome)
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                # Non-plan predictions share this ledger; they are not observer plans.
                continue

    @staticmethod
    def _goal_ids(plan: GroundedPlan) -> list[str]:
        return [
            item.subject + "/" + item.attribute + "/" + item.value
            for item in plan.requested_goals
        ]

    def record_plan(self, plan_id: str, strategy_id: str, plan: GroundedPlan, *,
                    created_at: datetime, context_ref: str | None = None,
                    feedback_store=None, context=None) -> Prediction:
        for name, value in (("plan_id", plan_id), ("strategy_id", strategy_id)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if not isinstance(plan, GroundedPlan) or not plan.plan.reached_goal:
            raise ValueError("only a plan that reached its declared goal can be observed")
        if plan_id in self._plans:
            raise ValueError(f"duplicate plan_id: {plan_id}")
        expected = json.dumps(
            {
                "goal": self._goal_ids(plan),
                "goal_items": [
                    {"subject": item.subject, "attribute": item.attribute, "value": item.value}
                    for item in plan.requested_goals
                ],
                "actions": list(plan.plan.actions),
                "achieved": True,
            },
            ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        )
        prediction = Prediction(plan_id, strategy_id, expected, created_at, context_ref)
        if (feedback_store is None) != (context is None):
            raise ValueError("feedback_store and authenticated context must be supplied together")
        if feedback_store is not None:
            if not callable(getattr(feedback_store, "append_prediction", None)):
                raise TypeError("feedback_store must provide append_prediction(prediction, context=...)")
            feedback_store.append_prediction(prediction, context=context)
        self.ledger.record_prediction(prediction)
        self._plans[plan_id] = (plan, expected)
        return prediction

    def observe(self, plan_id: str, *, outcome_id: str, observed_actions: tuple[str, ...],
                final_state: WorldState, observed_at: datetime, source: str,
                verified: bool = False, provenance: str | None = None,
                observed_value: float | None = None, error_reason: str = "unspecified",
                feedback_store=None, context=None) -> PlanObservation:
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
            {
                "goal": self._goal_ids(plan),
                "goal_items": [
                    {"subject": item.subject, "attribute": item.attribute, "value": item.value}
                    for item in plan.requested_goals
                ],
                "actions": list(observed_actions),
                "achieved": achieved,
                "final_state": sorted(final_state.facts),
            },
            ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        )
        if not isinstance(error_reason, str) or not error_reason.strip():
            raise ValueError("error_reason must be a non-empty string")
        outcome = PredictionOutcome(
            outcome_id=outcome_id, prediction_id=plan_id, observed_outcome=observed,
            observed_at=observed_at, source=source, verified=verified,
            provenance=provenance, observed_value=observed_value,
        )
        if (feedback_store is None) != (context is None):
            raise ValueError("feedback_store and authenticated context must be supplied together")
        if feedback_store is not None:
            atomic_observation = getattr(feedback_store, "append_plan_observation", None)
            if callable(atomic_observation):
                atomic_observation(
                    outcome,
                    payload={
                        "prediction_id": plan_id,
                        "outcome_id": outcome_id,
                        "observed_actions": list(observed_actions),
                        "goal_achieved": achieved,
                        "final_state_facts": sorted(final_state.facts),
                        "verified": verified,
                        "provenance": provenance,
                        "observed_value": observed_value,
                        "error_reason": error_reason,
                    },
                    context=context,
                )
            else:
                if not callable(getattr(feedback_store, "append_outcome", None)):
                    raise TypeError("feedback_store must provide append_outcome(outcome, context=...)")
                feedback_store.append_outcome(outcome, context=context)
        self.ledger.record_outcome(outcome)
        assessment = self.ledger.assess(plan_id)
        return PlanObservation(
            prediction_id=plan_id, outcome_id=outcome_id,
            expected_actions=plan.plan.actions, observed_actions=observed_actions,
            action_sequence_match=observed_actions == plan.plan.actions,
            goal_achieved=achieved, assessment=assessment, final_state=final_state,
        )

    def validate_observation(self, observation: PlanObservation) -> FeedbackAssessment:
        """Reconcile the observation with this observer's canonical plan and ledger."""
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
        try:
            payload = json.loads(assessment.outcome.observed_outcome)
        except (TypeError, ValueError, json.JSONDecodeError):
            raise PermissionError("canonical outcome payload is malformed") from None
        expected_payload = {
            "goal": self._goal_ids(plan),
            "goal_items": [
                {"subject": item.subject, "attribute": item.attribute, "value": item.value}
                for item in plan.requested_goals
            ],
            "actions": list(observation.observed_actions),
            "achieved": observation.goal_achieved,
            "final_state": sorted(observation.final_state.facts),
        }
        if payload != expected_payload:
            raise PermissionError("observation differs from the canonical recorded execution trace")
        if observation.action_sequence_match != (observation.observed_actions == plan.plan.actions):
            raise PermissionError("observation action-match flag is inconsistent")
        return assessment

    def propose_revision(self, plan_id: str, revisions, *, proposal_id: str, error_kind,
                        diagnosis: str, revised_conclusion: str, created_at: datetime,
                        supporting_evidence_ids: tuple[str, ...] = (),
                        contradicting_evidence_ids: tuple[str, ...] = ()):
        from .revision import ReasoningRevisionLedger
        if not isinstance(revisions, ReasoningRevisionLedger):
            raise TypeError("revisions must be a ReasoningRevisionLedger")
        assessment = self.ledger.assess(plan_id)
        if assessment.status.value != "mismatch" or assessment.outcome is None:
            raise ValueError("revision requires a verified plan-goal or action-sequence mismatch")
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
