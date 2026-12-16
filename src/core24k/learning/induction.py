"""Conservative, evidence-linked induction of candidate semantic relations.

Induction emits hypotheses only. It never mutates SemanticMemory or promotes
observations into facts.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, TYPE_CHECKING

if TYPE_CHECKING:
    from core24k.memory.episodic import Episode


def _required(value: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


@dataclass(frozen=True)
class InductionObservation:
    """One explicitly extracted relation observation with provenance."""

    observation_id: str
    context_ref: str
    subject: str
    predicate: str
    object: str
    source: str
    verified: bool
    polarity: bool = True

    def __post_init__(self) -> None:
        for name in (
            "observation_id", "context_ref", "subject", "predicate", "object", "source"
        ):
            object.__setattr__(self, name, _required(getattr(self, name), name))
        if not isinstance(self.verified, bool):
            raise ValueError("verified must be boolean")
        if not isinstance(self.polarity, bool):
            raise ValueError("polarity must be boolean")


@dataclass(frozen=True)
class RelationProposal:
    """A candidate relation with explicit support and counter-evidence."""

    context_ref: str
    subject: str
    predicate: str
    object: str
    polarity: bool
    supporting_observation_ids: tuple[str, ...]
    contradicting_observation_ids: tuple[str, ...]
    status: str

    @property
    def support_count(self) -> int:
        return len(self.supporting_observation_ids)

    @property
    def contradiction_count(self) -> int:
        return len(self.contradicting_observation_ids)


def observations_from_episodes(
    episodes: Iterable[Episode],
    *,
    context_ref: str,
    verified_event_ids: Iterable[str] = (),
) -> tuple[InductionObservation, ...]:
    """Map explicit episode fields to candidate triples without assuming trust.

    The mapping is intentionally literal: subject --event_type--> outcome.
    An episode counts as verified only when its event_id appears in the
    separately supplied verified_event_ids allowlist. Its own provenance
    label or source string is not treated as proof of verification.
    """
    from core24k.memory.episodic import Episode

    context = _required(context_ref, "context_ref")
    items = tuple(episodes)
    if any(not isinstance(item, Episode) for item in items):
        raise TypeError("episodes must contain only Episode values")
    event_ids = [item.event_id for item in items]
    if len(event_ids) != len(set(event_ids)):
        raise ValueError("episode event_id values must be unique")
    if isinstance(verified_event_ids, str):
        raise ValueError("verified_event_ids must be an iterable of event IDs, not a string")
    verified = tuple(verified_event_ids)
    if any(not isinstance(item, str) or not item.strip() for item in verified):
        raise ValueError("verified_event_ids must contain non-empty strings")
    verified_set = set(verified)
    unknown = verified_set - set(event_ids)
    if unknown:
        raise ValueError(f"verified_event_ids reference unknown episodes: {sorted(unknown)}")
    return tuple(
        InductionObservation(
            observation_id=episode.event_id,
            context_ref=context,
            subject=episode.subject,
            predicate=episode.event_type,
            object=episode.outcome,
            source=episode.source,
            verified=episode.event_id in verified_set,
        )
        for episode in items
    )


class ConceptInductionEngine:
    """Propose repeated relations within one exact context, without graph mutation.

    Only verified observations count. The threshold is applied independently
    to each context and polarity. Opposite-polarity evidence is retained and
    marks an otherwise-supported proposal as contested.
    """

    def __init__(self, *, min_support: int = 3) -> None:
        if isinstance(min_support, bool) or not isinstance(min_support, int) or min_support < 2:
            raise ValueError("min_support must be an integer of at least 2")
        self.min_support = min_support

    def induce(self, observations: Iterable[InductionObservation]) -> tuple[RelationProposal, ...]:
        items = tuple(observations)
        if any(not isinstance(item, InductionObservation) for item in items):
            raise TypeError("observations must contain only InductionObservation values")
        ids = [item.observation_id for item in items]
        if len(ids) != len(set(ids)):
            raise ValueError("observation_id values must be unique within an induction batch")

        groups: dict[tuple[str, str, str, str, bool], list[str]] = {}
        for item in items:
            if not item.verified:
                continue
            key = (item.context_ref, item.subject, item.predicate, item.object, item.polarity)
            groups.setdefault(key, []).append(item.observation_id)

        proposals: list[RelationProposal] = []
        for key in sorted(groups):
            context_ref, subject, predicate, object_, polarity = key
            support = tuple(sorted(groups[key]))
            if len(support) < self.min_support:
                continue
            opposite_key = (context_ref, subject, predicate, object_, not polarity)
            contradictions = tuple(sorted(groups.get(opposite_key, ())))
            proposals.append(RelationProposal(
                context_ref=context_ref,
                subject=subject,
                predicate=predicate,
                object=object_,
                polarity=polarity,
                supporting_observation_ids=support,
                contradicting_observation_ids=contradictions,
                status="contested" if contradictions else "supported",
            ))
        return tuple(proposals)
