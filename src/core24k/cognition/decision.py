"""Evidence-aware deterministic choice selection.

This module is a bounded decision substrate. It does not generate thoughts,
learn values, or infer facts: it ranks explicit candidates against an explicit
belief ledger and abstains when evidence or separation is insufficient.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Iterable

from .beliefs import BeliefLedger, BeliefStatus, Proposition


def _finite(value: float, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{field} must be a finite number")
    return float(value)


@dataclass(frozen=True)
class DecisionCandidate:
    """One explicit option; utilities are caller-supplied, not learned values."""

    candidate_id: str
    description: str
    expected_utility: float
    evidence: tuple[Proposition, ...]
    hard_constraints: tuple[Proposition, ...] = ()
    risk_penalty: float = 0.0

    def __post_init__(self) -> None:
        for name in ("candidate_id", "description"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
            object.__setattr__(self, name, value.strip())
        if not isinstance(self.evidence, tuple) or not self.evidence:
            raise ValueError("evidence must be a non-empty tuple of propositions")
        if not all(isinstance(item, Proposition) for item in self.evidence):
            raise TypeError("evidence must contain Proposition values")
        if len(set(self.evidence)) != len(self.evidence):
            raise ValueError("evidence propositions must be unique")
        if not isinstance(self.hard_constraints, tuple):
            raise ValueError("hard_constraints must be a tuple")
        if not all(isinstance(item, Proposition) for item in self.hard_constraints):
            raise TypeError("hard_constraints must contain Proposition values")
        if len(set(self.hard_constraints)) != len(self.hard_constraints):
            raise ValueError("hard constraints must be unique")
        object.__setattr__(self, "expected_utility", _finite(self.expected_utility, "expected_utility"))
        penalty = _finite(self.risk_penalty, "risk_penalty")
        if penalty < 0:
            raise ValueError("risk_penalty must be non-negative")
        object.__setattr__(self, "risk_penalty", penalty)


@dataclass(frozen=True)
class ClaimAudit:
    proposition: Proposition
    status: str
    supporting_evidence_ids: tuple[str, ...]
    refuting_evidence_ids: tuple[str, ...]
    strongest_support: float
    strongest_refutation: float


@dataclass(frozen=True)
class CandidateAudit:
    candidate_id: str
    eligible: bool
    score: float | None
    evidence_coverage: float
    veto_reasons: tuple[str, ...]
    evidence: tuple[ClaimAudit, ...]
    hard_constraints: tuple[ClaimAudit, ...]


@dataclass(frozen=True)
class DecisionResult:
    selected_candidate_id: str | None
    status: str
    reason: str
    candidates: tuple[CandidateAudit, ...]

    @property
    def abstained(self) -> bool:
        return self.selected_candidate_id is None


class DecisionEngine:
    """Select an option only when explicit evidence and constraints permit it."""

    def __init__(
        self,
        *,
        minimum_evidence_coverage: float = 1.0,
        minimum_score: float = 0.0,
        minimum_margin: float = 0.05,
        uncertainty_penalty: float = 1.0,
    ) -> None:
        coverage = _finite(minimum_evidence_coverage, "minimum_evidence_coverage")
        if not 0.0 < coverage <= 1.0:
            raise ValueError("minimum_evidence_coverage must be in (0, 1]")
        margin = _finite(minimum_margin, "minimum_margin")
        if margin < 0:
            raise ValueError("minimum_margin must be non-negative")
        penalty = _finite(uncertainty_penalty, "uncertainty_penalty")
        if penalty < 0:
            raise ValueError("uncertainty_penalty must be non-negative")
        self.minimum_evidence_coverage = coverage
        self.minimum_score = _finite(minimum_score, "minimum_score")
        self.minimum_margin = margin
        self.uncertainty_penalty = penalty

    @staticmethod
    def _audit(ledger: BeliefLedger, proposition: Proposition) -> ClaimAudit:
        assessment = ledger.assess(proposition)
        return ClaimAudit(
            proposition=proposition,
            status=assessment.status.value,
            supporting_evidence_ids=tuple(item.evidence_id for item in assessment.supporting_evidence),
            refuting_evidence_ids=tuple(item.evidence_id for item in assessment.refuting_evidence),
            strongest_support=assessment.strongest_support,
            strongest_refutation=assessment.strongest_refutation,
        )

    def decide(
        self,
        candidates: Iterable[DecisionCandidate],
        *,
        beliefs: BeliefLedger,
    ) -> DecisionResult:
        if not isinstance(beliefs, BeliefLedger):
            raise TypeError("beliefs must be a BeliefLedger")
        options = tuple(candidates)
        if not options:
            return DecisionResult(None, "abstained", "no_candidates", ())
        if not all(isinstance(item, DecisionCandidate) for item in options):
            raise TypeError("all candidates must be DecisionCandidate instances")
        ids = [item.candidate_id for item in options]
        if len(ids) != len(set(ids)):
            raise ValueError("candidate_id values must be unique")

        audits: list[CandidateAudit] = []
        for candidate in options:
            evidence_audit = tuple(self._audit(beliefs, item) for item in candidate.evidence)
            constraint_audit = tuple(
                self._audit(beliefs, item) for item in candidate.hard_constraints
            )
            supported = sum(item.status == BeliefStatus.SUPPORTED.value for item in evidence_audit)
            coverage = supported / len(evidence_audit)
            vetoes = tuple(
                f"hard_constraint_{item.status}:{item.proposition.subject}/"
                f"{item.proposition.attribute}/{item.proposition.value}"
                for item in constraint_audit
                if item.status != BeliefStatus.SUPPORTED.value
            )
            if coverage < self.minimum_evidence_coverage:
                vetoes += ("insufficient_evidence_coverage",)
            eligible = not vetoes
            score = None
            if eligible:
                mean_strength = sum(item.strongest_support for item in evidence_audit) / len(evidence_audit)
                score = (
                    candidate.expected_utility
                    - candidate.risk_penalty
                    - (1.0 - coverage) * self.uncertainty_penalty
                    + 0.1 * mean_strength
                )
            audits.append(CandidateAudit(
                candidate.candidate_id, eligible, score, coverage, vetoes,
                evidence_audit, constraint_audit,
            ))

        ranked = sorted(
            (item for item in audits if item.eligible and item.score is not None),
            key=lambda item: (-float(item.score), item.candidate_id),
        )
        if not ranked:
            return DecisionResult(None, "abstained", "no_candidate_satisfies_evidence_and_constraints", tuple(audits))
        best = ranked[0]
        if float(best.score) < self.minimum_score:
            return DecisionResult(None, "abstained", "best_candidate_below_minimum_score", tuple(audits))
        if len(ranked) > 1:
            margin = float(best.score) - float(ranked[1].score)
            if margin < self.minimum_margin:
                return DecisionResult(None, "abstained", "candidate_scores_too_close", tuple(audits))
        return DecisionResult(best.candidate_id, "selected", "highest_supported_score", tuple(audits))
