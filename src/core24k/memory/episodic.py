"""Append-only episodic memory for sourced events and observed outcomes."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable


@dataclass(frozen=True)
class Episode:
    """A single event record; it stores claims about events, not inferred truth."""

    event_id: str
    occurred_at: datetime
    event_type: str
    subject: str
    actors: tuple[str, ...]
    outcome: str
    source: str
    provenance: str = "observed"
    asset_refs: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        for name in ("event_id", "event_type", "subject", "outcome", "source", "provenance"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
            object.__setattr__(self, name, value.strip())
        if not isinstance(self.occurred_at, datetime):
            raise ValueError("occurred_at must be a datetime")
        if self.occurred_at.tzinfo is None or self.occurred_at.utcoffset() is None:
            raise ValueError("occurred_at must be timezone-aware")
        object.__setattr__(self, "occurred_at", self.occurred_at.astimezone(timezone.utc))
        if isinstance(self.actors, str) or not isinstance(self.actors, tuple):
            raise ValueError("actors must be a tuple of non-empty strings")
        normalized = tuple(actor.strip() if isinstance(actor, str) else "" for actor in self.actors)
        if any(not actor for actor in normalized):
            raise ValueError("actors must contain only non-empty strings")
        object.__setattr__(self, "actors", normalized)
        if isinstance(self.asset_refs, (str, bytes)) or not isinstance(self.asset_refs, tuple):
            raise ValueError("asset_refs must be a tuple of (modality, private_asset_id) pairs")
        normalized_refs = []
        allowed = {"image", "visual_branch", "video"}
        for item in self.asset_refs:
            if not isinstance(item, tuple) or len(item) != 2:
                raise ValueError("each asset reference must be a modality/ID pair")
            modality, asset_id = item
            if modality not in allowed or not isinstance(asset_id, str) or not asset_id.strip():
                raise ValueError("asset references require a supported modality and private ID")
            normalized_refs.append((modality, asset_id.strip()))
        if len(normalized_refs) != len(set(normalized_refs)):
            raise ValueError("duplicate multimodal asset reference")
        object.__setattr__(self, "asset_refs", tuple(sorted(normalized_refs)))

    @property
    def modalities(self) -> tuple[str, ...]:
        """Modalities linked to this episode; refs identify private durable assets."""
        return tuple(sorted({modality for modality, _ in self.asset_refs}))


class EpisodicMemory:
    """In-process append-only event ledger with deterministic temporal queries.

    Episodes are never silently overwritten or evicted. Persistence, tenant
    isolation, retention policy, and cryptographic provenance belong to the
    storage layer and must be supplied by the host application.
    """

    def __init__(self) -> None:
        self._episodes: list[Episode] = []
        self._event_ids: set[str] = set()

    def add(self, episode: Episode) -> None:
        if not isinstance(episode, Episode):
            raise TypeError("episode must be an Episode")
        if episode.event_id in self._event_ids:
            raise ValueError(f"duplicate event_id: {episode.event_id}")
        self._episodes.append(episode)
        self._event_ids.add(episode.event_id)

    def extend(self, episodes: Iterable[Episode]) -> None:
        batch = tuple(episodes)
        ids = [item.event_id for item in batch]
        if len(ids) != len(set(ids)) or any(item in self._event_ids for item in ids):
            raise ValueError("episode batch contains duplicate or previously seen IDs")
        for item in batch:
            self.add(item)

    def query(
        self,
        *,
        subject: str | None = None,
        actor: str | None = None,
        event_type: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> tuple[Episode, ...]:
        """Return matching episodes in occurrence-time order (stable on ties)."""
        for name, value in (("start", start), ("end", end)):
            if value is not None:
                if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
                    raise ValueError(f"{name} must be a timezone-aware datetime")
                if name == "start":
                    start = value.astimezone(timezone.utc)
                else:
                    end = value.astimezone(timezone.utc)
        if start is not None and end is not None and start > end:
            raise ValueError("start cannot be later than end")
        for name, value in (("subject", subject), ("actor", actor), ("event_type", event_type)):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a non-empty string when supplied")
        matches = [
            (index, item) for index, item in enumerate(self._episodes)
            if (subject is None or item.subject == subject.strip())
            and (actor is None or actor.strip() in item.actors)
            and (event_type is None or item.event_type == event_type.strip())
            and (start is None or item.occurred_at >= start)
            and (end is None or item.occurred_at <= end)
        ]
        matches.sort(key=lambda pair: (pair[1].occurred_at, pair[0]))
        return tuple(item for _, item in matches)

    def all(self) -> tuple[Episode, ...]:
        return tuple(self._episodes)

    def __len__(self) -> int:
        return len(self._episodes)
