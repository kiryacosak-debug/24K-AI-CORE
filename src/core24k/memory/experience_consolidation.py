"""Deterministic consolidation of verified episodic experience.

This produces reviewable summaries, not semantic facts or autonomous policy
updates. All grouping is exact-context and provenance remains attached.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

from .episodic import Episode


@dataclass(frozen=True)
class ConsolidatedOutcome:
    outcome: str
    episode_count: int
    distinct_sources: tuple[str, ...]
    episode_ids: tuple[str, ...]
    first_seen: datetime
    last_seen: datetime
    status: str


@dataclass(frozen=True)
class ConsolidatedExperience:
    context_ref: str
    subject: str
    event_type: str
    actors: tuple[str, ...]
    outcomes: tuple[ConsolidatedOutcome, ...]
    status: str
    summary: str


@dataclass(frozen=True)
class ExperienceConsolidation:
    context_ref: str
    verified_episode_count: int
    recurring_experience_count: int
    contested_family_count: int
    experiences: tuple[ConsolidatedExperience, ...]


class ExperienceConsolidator:
    """Group verified episodes into recurring, emerging, or contested patterns."""

    @staticmethod
    def _key(value: str) -> str:
        return " ".join(value.split()).casefold()

    def consolidate(
        self,
        episodes: Iterable[Episode],
        *,
        context_ref: str,
        verified_event_ids: Iterable[str],
        min_support: int = 3,
        min_sources: int = 2,
    ) -> ExperienceConsolidation:
        if not isinstance(context_ref, str) or not context_ref.strip():
            raise ValueError("context_ref must be non-empty")
        for name, value in (("min_support", min_support), ("min_sources", min_sources)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(verified_event_ids, (str, bytes)):
            raise TypeError("verified_event_ids must be an iterable of IDs")
        verified_ids = tuple(verified_event_ids)
        if any(not isinstance(item, str) or not item.strip() for item in verified_ids):
            raise ValueError("verified_event_ids must contain non-empty strings")
        if len(verified_ids) != len(set(verified_ids)):
            raise ValueError("verified_event_ids must be unique")

        rows = tuple(episodes)
        if any(not isinstance(item, Episode) for item in rows):
            raise TypeError("episodes must contain only Episode values")
        ids = [item.event_id for item in rows]
        if len(ids) != len(set(ids)):
            raise ValueError("episode event IDs must be unique")
        by_id = {item.event_id: item for item in rows}
        unknown = set(verified_ids) - set(by_id)
        if unknown:
            raise ValueError(f"verified IDs reference unknown episodes: {sorted(unknown)}")

        verified = tuple(
            by_id[event_id] for event_id in sorted(
                verified_ids,
                key=lambda key: (by_id[key].occurred_at, key),
            )
        )
        families: dict[tuple[str, str, tuple[str, ...]], list[Episode]] = {}
        for episode in verified:
            family = (
                self._key(episode.subject),
                self._key(episode.event_type),
                tuple(self._key(actor) for actor in episode.actors),
            )
            families.setdefault(family, []).append(episode)

        experiences = []
        recurring_count = 0
        contested_count = 0
        for family in sorted(families):
            family_rows = families[family]
            outcomes: dict[str, list[Episode]] = {}
            outcome_labels: dict[str, str] = {}
            for episode in family_rows:
                key = self._key(episode.outcome)
                outcomes.setdefault(key, []).append(episode)
                outcome_labels.setdefault(key, episode.outcome)
            contested = len(outcomes) > 1
            if contested:
                contested_count += 1
            consolidated_outcomes = []
            for outcome_key in sorted(outcomes):
                items = outcomes[outcome_key]
                sources = tuple(sorted({item.source for item in items}))
                if contested:
                    status = "CONTESTED"
                elif len(items) >= min_support and len(sources) >= min_sources:
                    status = "RECURRING"
                    recurring_count += 1
                elif len(items) >= min_support:
                    status = "REPEATED_SINGLE_SOURCE"
                else:
                    status = "EMERGING"
                consolidated_outcomes.append(ConsolidatedOutcome(
                    outcome=outcome_labels[outcome_key],
                    episode_count=len(items),
                    distinct_sources=sources,
                    episode_ids=tuple(sorted(item.event_id for item in items)),
                    first_seen=min(item.occurred_at for item in items),
                    last_seen=max(item.occurred_at for item in items),
                    status=status,
                ))
            representative = min(
                family_rows,
                key=lambda item: (item.occurred_at, item.event_id),
            )
            actor_labels = representative.actors
            subject = representative.subject
            event_type = representative.event_type
            outcome_text = "; ".join(
                f"{item.outcome} ({item.episode_count} episodes, {len(item.distinct_sources)} sources)"
                for item in consolidated_outcomes
            )
            summary = (
                f"{subject} — {event_type}; actors: "
                f"{', '.join(actor_labels) if actor_labels else 'none recorded'}; "
                f"observed outcomes: {outcome_text}."
            )
            experiences.append(ConsolidatedExperience(
                context_ref=context_ref.strip(),
                subject=subject,
                event_type=event_type,
                actors=actor_labels,
                outcomes=tuple(consolidated_outcomes),
                status="CONTESTED" if contested else consolidated_outcomes[0].status,
                summary=summary,
            ))

        return ExperienceConsolidation(
            context_ref=context_ref.strip(),
            verified_episode_count=len(verified),
            recurring_experience_count=recurring_count,
            contested_family_count=contested_count,
            experiences=tuple(experiences),
        )
