"""Auditable diagnosis and explicit revision proposals from verified outcomes."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any
from core24k.auth.session import PrincipalContext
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
        return RevisionStatus.CONTESTED if self.contradicting_evidence_ids else RevisionStatus.PROPOSED

@dataclass(frozen=True)
class RevisionDecision:
    decision_id: str
    proposal_id: str
    status: RevisionStatus
    rationale: str
    decided_at: datetime
    evaluation_id: str | None = None
    evaluation_risk: str | None = None

class ReasoningRevisionLedger:
    """Append-only proposals/decisions; never edits beliefs, policies, or model weights."""
    def __init__(self, *, store: Any | None = None, context: PrincipalContext | None = None) -> None:
        if (store is None) != (context is None):
            raise ValueError("store and authenticated context must be configured together")
        self.store, self.context = store, context
        self._proposals: dict[str, RevisionProposal] = {}
        self._decisions: dict[str, RevisionDecision] = {}
        self._decision_by_proposal: dict[str, str] = {}
        if store is not None:
            state = store.load(context=context)
            for item in state["proposals"]:
                value = _proposal_from_record(item); self._proposals[value.proposal_id] = value
            for item in state["decisions"]:
                value = _decision_from_record(item); self._decisions[value.decision_id] = value
                self._decision_by_proposal[value.proposal_id] = value.decision_id

    def propose(self, learning: LearningLedger, *, proposal_id: str, prediction_id: str,
                error_kind: ReasoningErrorKind, diagnosis: str, revised_conclusion: str,
                supporting_evidence_ids: tuple[str, ...], created_at: datetime,
                contradicting_evidence_ids: tuple[str, ...] = ()) -> RevisionProposal:
        for name, value in (("proposal_id", proposal_id), ("prediction_id", prediction_id),
                            ("diagnosis", diagnosis), ("revised_conclusion", revised_conclusion)):
            if not isinstance(value, str) or not value.strip(): raise ValueError(f"{name} must be a non-empty string")
        if not isinstance(error_kind, ReasoningErrorKind): raise ValueError("error_kind must be a ReasoningErrorKind")
        _require_aware(created_at, "created_at")
        if proposal_id in self._proposals: raise ValueError(f"duplicate proposal_id: {proposal_id}")
        assessment = learning.assess(prediction_id)
        if assessment.status is not FeedbackStatus.MISMATCH or assessment.outcome is None:
            raise ValueError("revision proposals require a verified prediction mismatch")
        if not assessment.outcome.verified or not assessment.outcome.provenance:
            raise ValueError("revision proposals require verified outcome provenance")
        supporting = _evidence_ids(supporting_evidence_ids, "supporting_evidence_ids")
        contradicting = _evidence_ids(contradicting_evidence_ids, "contradicting_evidence_ids", allow_empty=True)
        if assessment.outcome.outcome_id not in supporting: raise ValueError("supporting evidence must include the verified outcome ID")
        if set(supporting) & set(contradicting): raise ValueError("evidence cannot support and contradict the same proposal")
        if created_at < assessment.outcome.observed_at: raise ValueError("revision proposal cannot precede its observed outcome")
        proposal = RevisionProposal(proposal_id, prediction_id, assessment.prediction.strategy_id,
            assessment.prediction.context_ref, error_kind, assessment.prediction.expected_outcome,
            assessment.outcome.observed_outcome, diagnosis.strip(), revised_conclusion.strip(),
            supporting, contradicting, created_at)
        if self.store is not None: self.store.append_proposal(proposal, context=self.context)
        self._proposals[proposal_id] = proposal
        return proposal

    def propose_from_calibration(self, learning: LearningLedger, forecast_calibrator: Any, *,
            proposal_id: str, prediction_id: str, action_id: str, created_at: datetime,
            minimum_samples: int = 3) -> RevisionProposal | None:
        if not callable(getattr(forecast_calibrator, "diagnose", None)) or not callable(getattr(forecast_calibrator, "history", None)):
            raise TypeError("forecast_calibrator must provide diagnose() and history()")
        if not isinstance(action_id, str) or not action_id.strip(): raise ValueError("action_id must be a non-empty action identifier")
        if isinstance(minimum_samples, bool) or not isinstance(minimum_samples, int) or minimum_samples < 2:
            raise ValueError("minimum_samples must be an integer of at least two")
        assessment = learning.assess(prediction_id); outcome = assessment.outcome
        if assessment.status is not FeedbackStatus.MISMATCH or outcome is None:
            raise ValueError("calibration revisions require a verified prediction mismatch")
        if not outcome.verified or not outcome.provenance or outcome.observed_value is None:
            raise ValueError("calibration revisions require verified numeric outcome provenance")
        if not any(item.forecast_id == prediction_id for item in forecast_calibrator.history(action_id)):
            raise ValueError("prediction has no calibrated forecast record for this action")
        diagnosis = forecast_calibrator.diagnose(action_id, minimum_samples=minimum_samples)
        if diagnosis is None or diagnosis.calibration == "well_calibrated": return None
        kinds = {"risk_underestimated": ReasoningErrorKind.EXECUTION,
            "unmodeled_transition": ReasoningErrorKind.REASONING, "state_mismatch": ReasoningErrorKind.PERCEPTION,
            "resource_cost": ReasoningErrorKind.EXECUTION, "observation_incomplete": ReasoningErrorKind.MISSING_CONTEXT,
            "outcome_bias": ReasoningErrorKind.REASONING, "unspecified": ReasoningErrorKind.AMBIGUOUS_EVIDENCE}
        kind = kinds.get(diagnosis.dominant_error_reason, ReasoningErrorKind.AMBIGUOUS_EVIDENCE)
        detail = (f"Repeated verified calibration for action {action_id!r}: {diagnosis.sample_count} samples; "
            f"{diagnosis.calibration}; mean bias {diagnosis.mean_bias:.4f}; mean absolute error "
            f"{diagnosis.mean_absolute_error:.4f}; dominant reason {diagnosis.dominant_error_reason!r}.")
        revised = (f"Candidate adjustment only: {diagnosis.recommended_strategy_adjustment}; "
            f"utility shift {diagnosis.recommended_utility_shift:+.4f}; confidence penalty "
            f"{diagnosis.confidence_penalty:.4f}. Require independent review before changing planner behavior.")
        return self.propose(learning, proposal_id=proposal_id, prediction_id=prediction_id,
            error_kind=kind, diagnosis=detail, revised_conclusion=revised,
            supporting_evidence_ids=(outcome.outcome_id,), created_at=created_at)

    def decide(self, proposal_id: str, *, decision_id: str, accept: bool,
                rationale: str, decided_at: datetime, evaluation: Any | None = None) -> RevisionDecision:
        if proposal_id not in self._proposals: raise KeyError(f"unknown proposal_id: {proposal_id}")
        if not isinstance(decision_id, str) or not decision_id.strip(): raise ValueError("decision_id must be a non-empty string")
        if not isinstance(rationale, str) or not rationale.strip(): raise ValueError("rationale must be a non-empty string")
        if not isinstance(accept, bool): raise ValueError("accept must be boolean")
        _require_aware(decided_at, "decided_at")
        if decision_id in self._decisions: raise ValueError(f"duplicate decision_id: {decision_id}")
        proposal = self._proposals[proposal_id]
        if proposal_id in self._decision_by_proposal: raise ValueError("a proposal can have only one final decision")
        if decided_at < proposal.created_at: raise ValueError("decision cannot precede its proposal")
        if accept and proposal.status is RevisionStatus.CONTESTED: raise ValueError("contested proposals cannot be accepted")
        if accept:
            from core24k.cognition.revision_evaluation import RevisionEvaluation, EvaluationDisposition
            if not isinstance(evaluation, RevisionEvaluation):
                raise PermissionError("acceptance requires a completed proposal evaluation")
            if evaluation.proposal_id != proposal_id:
                raise PermissionError("evaluation belongs to a different proposal")
            if evaluation.disposition is not EvaluationDisposition.READY:
                raise PermissionError("proposal evaluation is not ready for acceptance")
        decision = RevisionDecision(decision_id, proposal_id,
            RevisionStatus.ACCEPTED if accept else RevisionStatus.REJECTED, rationale.strip(), decided_at,
            evaluation.evaluation_id if accept else None, evaluation.risk.value if accept else None)
        if self.store is not None: self.store.append_decision(decision, context=self.context)
        self._decisions[decision_id] = decision; self._decision_by_proposal[proposal_id] = decision_id
        return decision

    def proposal(self, proposal_id: str) -> RevisionProposal:
        try: return self._proposals[proposal_id]
        except KeyError: raise KeyError(f"unknown proposal_id: {proposal_id}") from None
    def status(self, proposal_id: str) -> RevisionStatus:
        proposal = self.proposal(proposal_id); decision_id = self._decision_by_proposal.get(proposal_id)
        return proposal.status if decision_id is None else self._decisions[decision_id].status
    def proposals(self) -> tuple[RevisionProposal, ...]:
        return tuple(sorted(self._proposals.values(), key=lambda item: (item.created_at, item.proposal_id)))
    def decisions(self) -> tuple[RevisionDecision, ...]:
        return tuple(sorted(self._decisions.values(), key=lambda item: (item.decided_at, item.decision_id)))

def _proposal_from_record(item: dict[str, Any]) -> RevisionProposal:
    return RevisionProposal(item["proposal_id"], item["prediction_id"], item["strategy_id"], item.get("context_ref"),
        ReasoningErrorKind(item["error_kind"]), item["prior_conclusion"], item["observed_outcome"], item["diagnosis"],
        item["revised_conclusion"], tuple(item["supporting_evidence_ids"]), tuple(item["contradicting_evidence_ids"]),
        datetime.fromisoformat(item["created_at"]))

def _decision_from_record(item: dict[str, Any]) -> RevisionDecision:
    return RevisionDecision(item["decision_id"], item["proposal_id"], RevisionStatus(item["status"]),
        item["rationale"], datetime.fromisoformat(item["decided_at"]),
        item.get("evaluation_id"), item.get("evaluation_risk"))

def _evidence_ids(values: tuple[str, ...], field: str, *, allow_empty: bool = False) -> tuple[str, ...]:
    if not isinstance(values, tuple) or (not values and not allow_empty): raise ValueError(f"{field} must be a non-empty tuple of evidence IDs")
    if any(not isinstance(value, str) or not value.strip() for value in values): raise ValueError(f"{field} must contain non-empty strings")
    if len(values) != len(set(values)): raise ValueError(f"{field} cannot contain duplicate IDs")
    return tuple(value.strip() for value in values)

def _require_aware(value: datetime, field: str) -> None:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
