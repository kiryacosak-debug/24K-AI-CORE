"""Safe projection from evidence-backed beliefs into symbolic planner facts."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Iterable

from .beliefs import BeliefLedger, BeliefStatus, Proposition
from .symbolic import WorldState


@dataclass(frozen=True)
class BeliefProjection:
    """Planner-ready supported facts plus explicit reasons for excluded claims."""

    state: WorldState
    included: tuple[Proposition, ...]
    excluded: tuple[tuple[Proposition, BeliefStatus, str], ...]


def proposition_fact(proposition: Proposition) -> str:
    """Encode a proposition without delimiter collisions."""
    return json.dumps(
        [proposition.subject, proposition.attribute, proposition.value],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def project_supported_beliefs(
    ledger: BeliefLedger,
    propositions: Iterable[Proposition],
    *,
    minimum_confidence: float = 0.0,
) -> BeliefProjection:
    """Only supported, sufficiently evidenced propositions become planner facts.

    Unknown, refuted, and contested propositions are never silently promoted to
    hard preconditions. Low-confidence supported observations are also excluded.
    This projection is intentionally conservative and auditable.
    """
    if isinstance(minimum_confidence, bool) or not isinstance(minimum_confidence, (int, float)):
        raise ValueError("minimum_confidence must be between 0 and 1")
    if not 0.0 <= float(minimum_confidence) <= 1.0:
        raise ValueError("minimum_confidence must be between 0 and 1")
    unique = tuple(dict.fromkeys(propositions))
    included: list[Proposition] = []
    excluded: list[tuple[Proposition, BeliefStatus, str]] = []
    facts: set[str] = set()
    for proposition in unique:
        assessment = ledger.assess(proposition)
        if assessment.status is not BeliefStatus.SUPPORTED:
            excluded.append((proposition, assessment.status, "belief_not_uncontested_supported"))
        elif assessment.strongest_support < float(minimum_confidence):
            excluded.append((proposition, assessment.status, "below_minimum_confidence"))
        else:
            included.append(proposition)
            facts.add(proposition_fact(proposition))
    return BeliefProjection(
        state=WorldState(frozenset(facts)),
        included=tuple(included),
        excluded=tuple(excluded),
    )
