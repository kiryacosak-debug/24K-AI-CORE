"""Deterministic evidence audit and promotion gate for reasoning revisions.

The evaluator checks evidence coverage and provenance. It deliberately does not
claim semantic entailment between free-text conclusions and evidence records.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Iterable

from core24k.cognition.beliefs import Evidence
from core24k.cognition.revision import RevisionProposal
from core24k.learning.feedback import FeedbackStatus, LearningLedger


class EvaluationRisk(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    BLOCKED = "blocked"


class EvaluationDisposition(str, Enum):
    READY = "ready"
    REVIEW_REQUIRED = "review_required"
    BLOCKED = "blocked"


@dataclass(frozen=True)
class RevisionEvaluation:
    evaluation_id: str
    proposal_id: str
    risk: EvaluationRisk
    disposition: EvaluationDisposition
    supporting_source_count: int
    resolved_support_ids: tuple[str, ...]
    resolved_contradiction_ids: tuple[str, ...]
    reason_codes: tuple[str, ...]
    evaluated_at: datetime


class RevisionProposalEvaluator:
    """Audit exact evidence references before a human can accept a revision."""

    def evaluate(
        self,
        proposal: RevisionProposal,
        learning: LearningLedger,
        evidence: Iterable[Evidence],
        *,
        evaluation_id: str,
        evaluated_at: datetime,
    ) -> RevisionEvaluation:
        if not isinstance(proposal, RevisionProposal):
            raise TypeError("proposal must be a RevisionProposal")
        if not isinstance(learning, LearningLedger):
            raise TypeError("learning must be a LearningLedger")
        if not isinstance(evaluation_id, str) or not evaluation_id.strip():
            raise ValueError("evaluation_id must be non-empty")
        if not isinstance(evaluated_at, datetime) or evaluated_at.tzinfo is None or evaluated_at.utcoffset() is None:
            raise ValueError("evaluated_at must be timezone-aware")
        records = tuple(evidence)
        if any(not isinstance(item, Evidence) for item in records):
            raise TypeError("evidence must contain only Evidence records")
        by_id = {item.evidence_id: item for item in records}
        if len(by_id) != len(records):
            raise ValueError("evidence contains duplicate IDs")

        reasons: list[str] = []
        assessment = learning.assess(proposal.prediction_id)
        if assessment.status is not FeedbackStatus.MISMATCH or assessment.outcome is None:
            reasons.append("prediction_no_longer_has_verified_mismatch")
        else:
            outcome = assessment.outcome
            if not outcome.verified or not outcome.provenance:
                reasons.append("verified_outcome_provenance_missing")
            if outcome.outcome_id not in proposal.supporting_evidence_ids:
                reasons.append("verified_outcome_not_cited")
            if outcome.observed_outcome != proposal.observed_outcome:
                reasons.append("proposal_observation_is_stale")
            if assessment.prediction.expected_outcome != proposal.prior_conclusion:
                reasons.append("proposal_prior_conclusion_is_stale")
            if assessment.prediction.strategy_id != proposal.strategy_id or assessment.prediction.context_ref != proposal.context_ref:
                reasons.append("proposal_context_or_strategy_mismatch")

        prior = " ".join(proposal.prior_conclusion.casefold().split())
        revised = " ".join(proposal.revised_conclusion.casefold().split())
        if not revised or revised == prior:
            reasons.append("revision_does_not_change_conclusion")

        outcome_id = assessment.outcome.outcome_id if assessment.outcome is not None else None
        support_ids = tuple(item for item in proposal.supporting_evidence_ids if item != outcome_id)
        missing_support = tuple(item for item in support_ids if item not in by_id)
        missing_contradictions = tuple(item for item in proposal.contradicting_evidence_ids if item not in by_id)
        if missing_support:
            reasons.append("supporting_evidence_reference_unresolved")
        if missing_contradictions:
            reasons.append("contradicting_evidence_reference_unresolved")
        resolved_support = tuple(item for item in support_ids if item in by_id)
        resolved_contradictions = tuple(item for item in proposal.contradicting_evidence_ids if item in by_id)
        if any(not by_id[item].supports for item in resolved_support):
            reasons.append("support_reference_is_marked_refuting")
        if any(by_id[item].supports for item in resolved_contradictions):
            reasons.append("contradiction_reference_is_marked_supporting")
        if proposal.contradicting_evidence_ids:
            reasons.append("proposal_contains_contradictory_evidence")

        sources = set()
        if assessment.outcome is not None and assessment.outcome.verified:
            sources.add(assessment.outcome.source.strip().casefold())
        for evidence_id in resolved_support:
            record = by_id[evidence_id]
            if record.supports:
                sources.add(record.source.strip().casefold())
        source_count = len(sources)

        blocking_codes = {
            "prediction_no_longer_has_verified_mismatch",
            "verified_outcome_provenance_missing",
            "verified_outcome_not_cited",
            "proposal_observation_is_stale",
            "proposal_prior_conclusion_is_stale",
            "proposal_context_or_strategy_mismatch",
            "revision_does_not_change_conclusion",
            "supporting_evidence_reference_unresolved",
            "contradicting_evidence_reference_unresolved",
            "support_reference_is_marked_refuting",
            "contradiction_reference_is_marked_supporting",
            "proposal_contains_contradictory_evidence",
        }
        if any(code in blocking_codes for code in reasons):
            risk, disposition = EvaluationRisk.BLOCKED, EvaluationDisposition.BLOCKED
        elif source_count < 2:
            reasons.append("independent_supporting_source_required")
            risk, disposition = EvaluationRisk.HIGH, EvaluationDisposition.REVIEW_REQUIRED
        elif source_count < 3:
            reasons.append("limited_independent_source_diversity")
            risk, disposition = EvaluationRisk.MEDIUM, EvaluationDisposition.REVIEW_REQUIRED
        else:
            risk, disposition = EvaluationRisk.LOW, EvaluationDisposition.READY

        return RevisionEvaluation(
            evaluation_id=evaluation_id.strip(),
            proposal_id=proposal.proposal_id,
            risk=risk,
            disposition=disposition,
            supporting_source_count=source_count,
            resolved_support_ids=resolved_support,
            resolved_contradiction_ids=resolved_contradictions,
            reason_codes=tuple(reasons),
            evaluated_at=evaluated_at,
        )
