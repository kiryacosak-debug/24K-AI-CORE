"""Held-out testing for induced relation hypotheses."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable

from .induction import InductionObservation, RelationProposal


class HypothesisStatus(str, Enum):
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    SUPPORTED = "supported"
    REJECTED = "rejected"
    CONTESTED = "contested"


@dataclass(frozen=True)
class HypothesisEvaluation:
    context_ref: str
    subject: str
    predicate: str
    object: str
    polarity: bool
    status: HypothesisStatus
    test_observation_ids: tuple[str, ...]
    matching_count: int
    contradicting_count: int
    accuracy: float | None
    minimum_accuracy: float

    @property
    def test_count(self) -> int:
        return self.matching_count + self.contradicting_count

    def matches(self, proposal: RelationProposal) -> bool:
        return (
            isinstance(proposal, RelationProposal)
            and (self.context_ref, self.subject, self.predicate, self.object, self.polarity)
            == (proposal.context_ref, proposal.subject, proposal.predicate,
                proposal.object, proposal.polarity)
        )


class HypothesisEvaluator:
    """Evaluate an induced relation on independent, verified observations only."""

    def __init__(self, *, min_test_cases: int = 3, minimum_accuracy: float = 1.0):
        if isinstance(min_test_cases, bool) or not isinstance(min_test_cases, int) or min_test_cases < 1:
            raise ValueError("min_test_cases must be a positive integer")
        if isinstance(minimum_accuracy, bool) or not isinstance(minimum_accuracy, (int, float)):
            raise ValueError("minimum_accuracy must be a finite number in [0, 1]")
        if not 0.0 <= float(minimum_accuracy) <= 1.0:
            raise ValueError("minimum_accuracy must be a finite number in [0, 1]")
        self.min_test_cases = min_test_cases
        self.minimum_accuracy = float(minimum_accuracy)

    def evaluate(
        self,
        proposal: RelationProposal,
        observations: Iterable[InductionObservation],
    ) -> HypothesisEvaluation:
        if not isinstance(proposal, RelationProposal):
            raise TypeError("proposal must be a RelationProposal")
        if proposal.status != "supported":
            raise ValueError("only uncontested supported proposals can be tested")
        items = tuple(observations)
        if any(not isinstance(item, InductionObservation) for item in items):
            raise TypeError("observations must contain only InductionObservation values")
        ids = [item.observation_id for item in items]
        if len(ids) != len(set(ids)):
            raise ValueError("test observation IDs must be unique")
        training_ids = set(proposal.supporting_observation_ids) | set(proposal.contradicting_observation_ids)
        if training_ids.intersection(ids):
            raise ValueError("held-out observations must be disjoint from induction evidence")

        relevant = tuple(
            item for item in items
            if item.verified
            and item.context_ref == proposal.context_ref
            and item.subject == proposal.subject
            and item.predicate == proposal.predicate
            and item.object == proposal.object
        )
        matching = tuple(item for item in relevant if item.polarity is proposal.polarity)
        contradicting = tuple(item for item in relevant if item.polarity is not proposal.polarity)
        count = len(relevant)
        accuracy = len(matching) / count if count else None
        if count < self.min_test_cases:
            status = HypothesisStatus.INSUFFICIENT_EVIDENCE
        elif contradicting:
            status = HypothesisStatus.CONTESTED
        elif accuracy is not None and accuracy >= self.minimum_accuracy:
            status = HypothesisStatus.SUPPORTED
        else:
            status = HypothesisStatus.REJECTED
        return HypothesisEvaluation(
            context_ref=proposal.context_ref,
            subject=proposal.subject,
            predicate=proposal.predicate,
            object=proposal.object,
            polarity=proposal.polarity,
            status=status,
            test_observation_ids=tuple(sorted(item.observation_id for item in relevant)),
            matching_count=len(matching),
            contradicting_count=len(contradicting),
            accuracy=accuracy,
            minimum_accuracy=self.minimum_accuracy,
        )
