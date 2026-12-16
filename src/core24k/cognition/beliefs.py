"""Provenance-aware belief ledger that preserves uncertainty and contradictions."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from math import isfinite
from typing import Iterable


@dataclass(frozen=True, order=True)
class Proposition:
    """A normalized subject/attribute/value statement about the world."""

    subject: str
    attribute: str
    value: str

    def __post_init__(self) -> None:
        for name in ("subject", "attribute", "value"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
            object.__setattr__(self, name, value.strip())


@dataclass(frozen=True)
class Evidence:
    """One sourced observation; confidence is a source assessment, not truth."""

    evidence_id: str
    proposition: Proposition
    source: str
    confidence: float
    observed_at: datetime
    supports: bool = True
    provenance: str = "direct_observation"

    def __post_init__(self) -> None:
        for name in ("evidence_id", "source", "provenance"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
            object.__setattr__(self, name, value.strip())
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)):
            raise ValueError("confidence must be a finite number between 0 and 1")
        if not isfinite(float(self.confidence)) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be a finite number between 0 and 1")
        if not isinstance(self.supports, bool):
            raise ValueError("supports must be boolean")
        if self.observed_at.tzinfo is None or self.observed_at.utcoffset() is None:
            raise ValueError("observed_at must be timezone-aware")
        object.__setattr__(self, "confidence", float(self.confidence))
        object.__setattr__(self, "observed_at", self.observed_at.astimezone(timezone.utc))


class BeliefStatus(str, Enum):
    UNKNOWN = "unknown"
    SUPPORTED = "supported"
    REFUTED = "refuted"
    CONTESTED = "contested"


@dataclass(frozen=True)
class BeliefAssessment:
    proposition: Proposition
    status: BeliefStatus
    supporting_evidence: tuple[Evidence, ...]
    refuting_evidence: tuple[Evidence, ...]
    strongest_support: float
    strongest_refutation: float


class BeliefLedger:
    """Append-only evidence ledger; conflicting claims are never silently erased.

    The ledger deliberately does not convert confidence into a probability that
    a proposition is true. It reports provenance, strongest evidence on each
    side, and whether the available record is unknown, supported, refuted, or
    contested. Repeated evidence IDs are rejected to prevent accidental replay.
    """

    def __init__(self) -> None:
        self._evidence: list[Evidence] = []
        self._ids: set[str] = set()

    def add(self, evidence: Evidence) -> None:
        if evidence.evidence_id in self._ids:
            raise ValueError(f"duplicate evidence_id: {evidence.evidence_id}")
        self._ids.add(evidence.evidence_id)
        self._evidence.append(evidence)

    def extend(self, evidence: Iterable[Evidence]) -> None:
        batch = tuple(evidence)
        incoming = [item.evidence_id for item in batch]
        if len(incoming) != len(set(incoming)) or any(item in self._ids for item in incoming):
            raise ValueError("evidence batch contains duplicate or previously seen IDs")
        for item in batch:
            self.add(item)

    def assess(self, proposition: Proposition) -> BeliefAssessment:
        matching = tuple(item for item in self._evidence if item.proposition == proposition)
        supporting = tuple(item for item in matching if item.supports)
        refuting = tuple(item for item in matching if not item.supports)
        if supporting and refuting:
            status = BeliefStatus.CONTESTED
        elif supporting:
            status = BeliefStatus.SUPPORTED
        elif refuting:
            status = BeliefStatus.REFUTED
        else:
            status = BeliefStatus.UNKNOWN
        return BeliefAssessment(
            proposition=proposition,
            status=status,
            supporting_evidence=supporting,
            refuting_evidence=refuting,
            strongest_support=max((item.confidence for item in supporting), default=0.0),
            strongest_refutation=max((item.confidence for item in refuting), default=0.0),
        )

    def evidence_for(self, proposition: Proposition) -> tuple[Evidence, ...]:
        return tuple(item for item in self._evidence if item.proposition == proposition)

    def all_evidence(self) -> tuple[Evidence, ...]:
        return tuple(self._evidence)

    def __len__(self) -> int:
        return len(self._evidence)
