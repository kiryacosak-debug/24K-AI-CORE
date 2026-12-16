"""Auditable diagnosis and explicit revision proposals from verified outcomes."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum

from core24k.learning.feedback import FeedbackStatus, LearningLedger


class ReasoningErrorKind(str, Enum):
    PERCEPTION = "perception"
    REASONING = "reasoning"
    EXECUTION = "execution"
    MISSING_CONTEXT = "missing_context"
    AMBIGUOUS_EVIDENCE = "ambiguous_evidence"


class RevisionStatus(str, Enum):
    PROPOSED = "proposed"
    CONTESTED = "contested"
    ACCEPTED = "accepted"
    REJECTED = "rejected"


@dataclass(frozen=True)
class RevisionProposal:
    proposal_id: str
    prediction_id: str
    strategy_id: str
    context_ref: str | None
    error_kind: ReasoningErrorKind
    prior_conclusion: str
    observed_outcome: str
    diagnosis: str
    revised_conclusion: str
    supporting_evidence_ids: tuple[str, ...]
    contradicting_evidence_ids: tuple[str, ...]
    created_at: datetime

    @property
    def status(self) -> RevisionStatus:
        if self.contradicting_evidence_ids:
            return RevisionStatus.CONTESTED
        return RevisionStatus.PROPOSED


@dataclass(frozen=True)
class RevisionDecision:
    decision_id: str
    proposal_id: str
    status: RevisionStatus
    rationale: str
    decided_at: datetime


class ReasoningRevisionLedger:
    """Append-only proposals/decisions; never edits beliefs, policies, or model weights."""

    def __init__(self) -> None:
        self._proposals: dict[str, RevisionProposal] = {}
        self._decisions: dict[str, RevisionDecision] = {}
        self._decision_by_proposal: dict[str, str] = {}

    def propose(
        self,
        learning: LearningLedger,
        *,
        proposal_id: str,
        prediction_id: str,
        error_kind: ReasoningErrorKind,
        diagnosis: str,
        revised_conclusion: str,
        supporting_evidence_ids: tuple[str, ...],
        created_at: datetime,
        contradicting_evidence_ids: tuple[str, ...] = (),
    ) -> RevisionProposal:
        """Create a candidate only from a verified mismatch and traceable evidence."""
        for name, value in (
            ("proposal_id", proposal_id),
            ("prediction_id", prediction_id),
            ("diagnosis", diagnosis),
            ("revised_conclusion", revised_conclusion),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if not isinstance(error_kind, ReasoningErrorKind):
            raise ValueError("error_kind must be a ReasoningErrorKind")
        _require_aware(created_at, "created_at")
        if proposal_id in self._proposals:
            raise ValueError(f"duplicate proposal_id: {proposal_id}")

        assessment = learning.assess(prediction_id)
        if assessment.status is not FeedbackStatus.MISMATCH or assessment.outcome is None:
            raise ValueError("revision proposals require a verified prediction mismatch")
        if not assessment.outcome.verified or not assessment.outcome.provenance:
            raise ValueError("revision proposals require verified outcome provenance")

        supporting = _evidence_ids(supporting_evidence_ids, "supporting_evidence_ids")
        contradicting = _evidence_ids(
            contradicting_evidence_ids, "contradicting_evidence_ids", allow_empty=True
        )
        if assessment.outcome.outcome_id not in supporting:
            raise ValueError("supporting evidence must include the verified outcome ID")
        if set(supporting) & set(contradicting):
            raise ValueError("evidence cannot support and contradict the same proposal")
        if created_at < assessment.outcome.observed_at:
            raise ValueError("revision proposal cannot precede its observed outcome")

        proposal = RevisionProposal(
            proposal_id=proposal_id,
            prediction_id=prediction_id,
            strategy_id=assessment.prediction.strategy_id,
            context_ref=assessment.prediction.context_ref,
            error_kind=error_kind,
            prior_conclusion=assessment.prediction.expected_outcome,
            observed_outcome=assessment.outcome.observed_outcome,
            diagnosis=diagnosis.strip(),
            revised_conclusion=revised_conclusion.strip(),
            supporting_evidence_ids=supporting,
            contradicting_evidence_ids=contradicting,
            created_at=created_at,
        )
        self._proposals[proposal_id] = proposal
        return proposal

    def propose_from_calibration(
        self,
        learning: LearningLedger,
        forecast_calibrator: Any,
        *,
        proposal_id: str,
        prediction_id: str,
        action_id: str,
        created_at: datetime,
        minimum_samples: int = 3,
    ) -> RevisionProposal | None:
        """Turn a verified mismatch plus repeated calibration evidence into a proposal.

        This creates an auditable candidate only. It never applies the proposed
        adjustment to the planner, beliefs, policy, or model parameters.
        """
        if not callable(getattr(forecast_calibrator, "diagnose", None)) or not callable(
            getattr(forecast_calibrator, "history", None)
        ):
            raise TypeError("forecast_calibrator must provide diagnose() and history()")
        if not isinstance(action_id, str) or not action_id.strip():
            raise ValueError("action_id must be a non-empty action identifier")
        if isinstance(minimum_samples, bool) or not isinstance(minimum_samples, int) or minimum_samples < 2:
            raise ValueError("minimum_samples must be an integer of at least two")

        assessment = learning.assess(prediction_id)
        outcome = assessment.outcome
        if assessment.status is not FeedbackStatus.MISMATCH or outcome is None:
            raise ValueError("calibration revisions require a verified prediction mismatch")
        if not outcome.verified or not outcome.provenance or outcome.observed_value is None:
            raise ValueError("calibration revisions require verified numeric outcome provenance")

        history = forecast_calibrator.history(action_id)
        matching = [item for item in history if item.forecast_id == prediction_id]
        if not matching:
            raise ValueError("prediction has no calibrated forecast record for this action")
        diagnosis = forecast_calibrator.diagnose(action_id, minimum_samples=minimum_samples)
        if diagnosis is None or diagnosis.calibration == "well_calibrated":
            return None

        error_kinds = {
            "risk_underestimated": ReasoningErrorKind.EXECUTION,
            "unmodeled_transition": ReasoningErrorKind.REASONING,
            "state_mismatch": ReasoningErrorKind.PERCEPTION,
            "resource_cost": ReasoningErrorKind.EXECUTION,
            "observation_incomplete": ReasoningErrorKind.MISSING_CONTEXT,
            "outcome_bias": ReasoningErrorKind.REASONING,
            "unspecified": ReasoningErrorKind.AMBIGUOUS_EVIDENCE,
        }
        error_kind = error_kinds.get(
            diagnosis.dominant_error_reason, ReasoningErrorKind.AMBIGUOUS_EVIDENCE
        )
        diagnosis_text = (
            f"Repeated verified calibration for action {action_id!r}: "
            f"{diagnosis.sample_count} samples; {diagnosis.calibration}; "
            f"mean bias {diagnosis.mean_bias:.4f}; mean absolute error "
            f"{diagnosis.mean_absolute_error:.4f}; dominant reason "
            f"{diagnosis.dominant_error_reason!r}."
        )
        revised = (
            f"Candidate adjustment only: {diagnosis.recommended_strategy_adjustment}; "
            f"utility shift {diagnosis.recommended_utility_shift:+.4f}; "
            f"confidence penalty {diagnosis.confidence_penalty:.4f}. "
            "Require independent review before changing planner behavior."
        )
        return self.propose(
            learning,
            proposal_id=proposal_id,
            prediction_id=prediction_id,
            error_kind=error_kind,
            diagnosis=diagnosis_text,
            revised_conclusion=revised,
            supporting_evidence_ids=(outcome.outcome_id,),
            created_at=created_at,
        )

    def decide(
        self,
        proposal_id: str,
        *,
        decision_id: str,
        accept: bool,
        rationale: str,
        decided_at: datetime,
    ) -> RevisionDecision:
        """Record an explicit human/system acceptance or rejection decision."""
        if proposal_id not in self._proposals:
            raise KeyError(f"unknown proposal_id: {proposal_id}")
        if not isinstance(decision_id, str) or not decision_id.strip():
            raise ValueError("decision_id must be a non-empty string")
        if not isinstance(rationale, str) or not rationale.strip():
            raise ValueError("rationale must be a non-empty string")
        if not isinstance(accept, bool):
            raise ValueError("accept must be boolean")
        _require_aware(decided_at, "decided_at")
        if decision_id in self._decisions:
            raise ValueError(f"duplicate decision_id: {decision_id}")
        proposal = self._proposals[proposal_id]
        if proposal_id in self._decision_by_proposal:
            raise ValueError("a proposal can have only one final decision")
        if decided_at < proposal.created_at:
            raise ValueError("decision cannot precede its proposal")
        if accept and proposal.status is RevisionStatus.CONTESTED:
            raise ValueError("contested proposals cannot be accepted")

        decision = RevisionDecision(
            decision_id=decision_id,
            proposal_id=proposal_id,
            status=RevisionStatus.ACCEPTED if accept else RevisionStatus.REJECTED,
            rationale=rationale.strip(),
            decided_at=decided_at,
        )
        self._decisions[decision_id] = decision
        self._decision_by_proposal[proposal_id] = decision_id
        return decision

    def proposal(self, proposal_id: str) -> RevisionProposal:
        try:
            return self._proposals[proposal_id]
        except KeyError:
            raise KeyError(f"unknown proposal_id: {proposal_id}") from None

    def status(self, proposal_id: str) -> RevisionStatus:
        proposal = self.proposal(proposal_id)
        decision_id = self._decision_by_proposal.get(proposal_id)
        return proposal.status if decision_id is None else self._decisions[decision_id].status

    def proposals(self) -> tuple[RevisionProposal, ...]:
        return tuple(sorted(self._proposals.values(), key=lambda item: (item.created_at, item.proposal_id)))

    def decisions(self) -> tuple[RevisionDecision, ...]:
        return tuple(sorted(self._decisions.values(), key=lambda item: (item.decided_at, item.decision_id)))


def _evidence_ids(
    values: tuple[str, ...], field: str, *, allow_empty: bool = False
) -> tuple[str, ...]:
    if not isinstance(values, tuple) or (not values and not allow_empty):
        raise ValueError(f"{field} must be a non-empty tuple of evidence IDs")
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError(f"{field} must contain non-empty strings")
    if len(values) != len(set(values)):
        raise ValueError(f"{field} cannot contain duplicate IDs")
    return tuple(value.strip() for value in values)


def _require_aware(value: datetime, field: str) -> None:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
