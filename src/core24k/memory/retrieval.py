"""Tenant-scoped, provenance-aware retrieval and repeated-error tracking.

This is a deterministic lexical retrieval layer, not a learned embedding index.
It stores metadata and text only; persistence adapters can implement the same
contract in a later layer.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable


_TOKEN_RE = re.compile(r"[\w'-]+", re.UNICODE)


def _required(value: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _tokens(value: str) -> frozenset[str]:
    return frozenset(token.casefold() for token in _TOKEN_RE.findall(value))


@dataclass(frozen=True)
class MemoryRecord:
    memory_id: str
    tenant_id: str
    content: str
    memory_type: str
    source: str
    license_id: str
    rights_verified: bool
    provenance: str
    created_at: datetime
    tags: tuple[str, ...] = ()
    confidence: float = 1.0

    def __post_init__(self) -> None:
        for field in ("memory_id", "tenant_id", "content", "memory_type",
                      "source", "license_id", "provenance"):
            object.__setattr__(self, field, _required(getattr(self, field), field))
        if not isinstance(self.created_at, datetime) or self.created_at.tzinfo is None:
            raise ValueError("created_at must be a timezone-aware datetime")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))
        if self.rights_verified is not True:
            raise PermissionError("memory records require verified usage rights")
        if isinstance(self.tags, str) or not isinstance(self.tags, tuple):
            raise ValueError("tags must be a tuple of non-empty strings")
        normalized = tuple(_required(tag, "tag").casefold() for tag in self.tags)
        object.__setattr__(self, "tags", normalized)
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)):
            raise ValueError("confidence must be a finite number in [0, 1]")
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError("confidence must be a finite number in [0, 1]")
        object.__setattr__(self, "confidence", float(self.confidence))

    @property
    def content_sha256(self) -> str:
        return hashlib.sha256(self.content.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RetrievalHit:
    record: MemoryRecord
    score: float
    matched_terms: tuple[str, ...]


class ProvenanceMemory:
    """Append-only in-process store; every operation is tenant-scoped."""

    def __init__(self) -> None:
        self._records: dict[tuple[str, str], MemoryRecord] = {}

    def add(self, record: MemoryRecord, *, context: object | None = None) -> None:
        if not isinstance(record, MemoryRecord):
            raise TypeError("record must be a MemoryRecord")
        if context is not None and getattr(getattr(context, "tenant", None), "tenant_id", None) != record.tenant_id:
            raise PermissionError("source record does not match authenticated tenant")
        key = (record.tenant_id, record.memory_id)
        if key in self._records:
            raise ValueError("memory_id already exists for this tenant")
        self._records[key] = record

    def extend(self, records: Iterable[MemoryRecord], *, context: object | None = None) -> None:
        batch = tuple(records)
        keys = [(item.tenant_id, item.memory_id) for item in batch]
        if len(keys) != len(set(keys)) or any(key in self._records for key in keys):
            raise ValueError("batch contains duplicate or previously stored memory IDs")
        if any(not isinstance(item, MemoryRecord) for item in batch):
            raise TypeError("all records must be MemoryRecord instances")
        for item in batch:
            self.add(item, context=context)

    def retrieve(
        self,
        query: str,
        *,
        tenant_id: str,
        limit: int = 5,
        memory_types: tuple[str, ...] | None = None,
        require_verified: bool = True,
        context: object | None = None,
    ) -> tuple[RetrievalHit, ...]:
        query = _required(query, "query")
        if context is not None and getattr(getattr(context, "tenant", None), "tenant_id", None) != tenant_id:
            raise PermissionError("retrieval context does not match tenant_id")
        tenant_id = _required(tenant_id, "tenant_id")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("limit must be a non-negative integer")
        if not isinstance(require_verified, bool):
            raise ValueError("require_verified must be boolean")
        if memory_types is not None:
            if isinstance(memory_types, str) or not isinstance(memory_types, tuple):
                raise ValueError("memory_types must be a tuple of strings")
            memory_types = tuple(_required(item, "memory_type") for item in memory_types)
        terms = _tokens(query)
        if not terms or limit == 0:
            return ()
        hits: list[RetrievalHit] = []
        for record in self._records.values():
            if record.tenant_id != tenant_id:
                continue
            if memory_types is not None and record.memory_type not in memory_types:
                continue
            if require_verified and record.rights_verified is not True:
                continue
            content_terms = _tokens(record.content)
            tag_terms = frozenset(record.tags)
            matched = terms.intersection(content_terms | tag_terms)
            if not matched:
                continue
            # Deterministic lexical relevance; tags receive a modest boost.
            content_matches = len(terms.intersection(content_terms))
            tag_matches = len(terms.intersection(tag_terms))
            score = (content_matches + 1.5 * tag_matches) / len(terms)
            score *= record.confidence
            hits.append(RetrievalHit(record, score, tuple(sorted(matched))))
        hits.sort(key=lambda hit: (-hit.score, -hit.record.created_at.timestamp(),
                                   hit.record.memory_id))
        return tuple(hits[:limit])

    def for_tenant(self, tenant_id: str) -> tuple[MemoryRecord, ...]:
        tenant_id = _required(tenant_id, "tenant_id")
        return tuple(sorted(
            (item for item in self._records.values() if item.tenant_id == tenant_id),
            key=lambda item: (item.created_at, item.memory_id),
        ))

    def __len__(self) -> int:
        return len(self._records)


@dataclass(frozen=True)
class ErrorObservation:
    observation_id: str
    tenant_id: str
    category: str
    signature: str
    occurred_at: datetime
    source: str
    provenance: str

    def __post_init__(self) -> None:
        for field in ("observation_id", "tenant_id", "category", "signature",
                      "source", "provenance"):
            object.__setattr__(self, field, _required(getattr(self, field), field))
        if not isinstance(self.occurred_at, datetime) or self.occurred_at.tzinfo is None:
            raise ValueError("occurred_at must be timezone-aware")
        object.__setattr__(self, "occurred_at", self.occurred_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class ErrorPattern:
    tenant_id: str
    category: str
    signature: str
    occurrences: int
    first_seen: datetime
    last_seen: datetime
    observation_ids: tuple[str, ...]


class RepeatedErrorTracker:
    """Groups identical normalized error signatures without claiming causality."""

    def __init__(self) -> None:
        self._observations: dict[tuple[str, str], ErrorObservation] = {}

    def record(self, observation: ErrorObservation) -> None:
        if not isinstance(observation, ErrorObservation):
            raise TypeError("observation must be an ErrorObservation")
        key = (observation.tenant_id, observation.observation_id)
        if key in self._observations:
            raise ValueError("observation_id already exists for this tenant")
        self._observations[key] = observation

    def patterns(self, *, tenant_id: str, minimum_occurrences: int = 2) -> tuple[ErrorPattern, ...]:
        tenant_id = _required(tenant_id, "tenant_id")
        if (isinstance(minimum_occurrences, bool) or
                not isinstance(minimum_occurrences, int) or minimum_occurrences < 1):
            raise ValueError("minimum_occurrences must be a positive integer")
        groups: dict[tuple[str, str], list[ErrorObservation]] = {}
        for item in self._observations.values():
            if item.tenant_id == tenant_id:
                signature = " ".join(item.signature.casefold().split())
                groups.setdefault((item.category, signature), []).append(item)
        result = []
        for (category, signature), items in groups.items():
            items.sort(key=lambda item: (item.occurred_at, item.observation_id))
            if len(items) < minimum_occurrences:
                continue
            result.append(ErrorPattern(
                tenant_id, category, signature, len(items), items[0].occurred_at,
                items[-1].occurred_at, tuple(item.observation_id for item in items),
            ))
        result.sort(key=lambda item: (-item.occurrences, item.category, item.signature))
        return tuple(result)
