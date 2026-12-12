"""Tenant-safe consolidation policy for native associative memory."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import math

import torch
from torch import Tensor

from .neural import NeuralMemoryEntry, TenantNeuralMemoryStore


class ConsolidationAction(str, Enum):
    RETAINED = "retained"
    REINFORCED = "reinforced"
    DEFERRED = "deferred"


@dataclass(frozen=True)
class MemoryCandidate:
    entry_id: str
    tenant_id: str
    key: Tensor
    value: Tensor
    source: str
    license_id: str
    rights_verified: bool
    salience: float
    confidence: float
    support_count: int
    occurred_at: datetime
    protected: bool = False

    def __post_init__(self) -> None:
        for name in ("entry_id", "tenant_id", "source", "license_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
            object.__setattr__(self, name, value.strip())
        if not isinstance(self.key, Tensor) or not isinstance(self.value, Tensor):
            raise TypeError("key and value must be torch tensors")
        if self.key.ndim != 1 or self.value.shape != self.key.shape:
            raise ValueError("key and value must be matching vectors")
        if not bool(torch.isfinite(self.key).all()) or not bool(torch.isfinite(self.value).all()):
            raise ValueError("key and value must be finite")
        for name in ("salience", "confidence"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite number in [0, 1]")
            if not math.isfinite(float(value)) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be a finite number in [0, 1]")
            object.__setattr__(self, name, float(value))
        if type(self.support_count) is not int or self.support_count < 1:
            raise ValueError("support_count must be a positive integer")
        if not isinstance(self.occurred_at, datetime) or self.occurred_at.tzinfo is None:
            raise ValueError("occurred_at must be timezone-aware")
        if not isinstance(self.rights_verified, bool) or not isinstance(self.protected, bool):
            raise ValueError("rights_verified and protected must be boolean")
        object.__setattr__(self, "occurred_at", self.occurred_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class ConsolidationResult:
    action: ConsolidationAction
    score: float
    matched_entry_id: str | None
    reason: str


class MemoryConsolidator:
    """Scores candidate memories without crossing tenant boundaries.

    Retained candidates are inserted into the supplied in-process store.
    Near-duplicates reinforce an existing entry's counter in this consolidator;
    they do not overwrite its vectors. Counters are process-local, not durable.
    """

    def __init__(
        self, *, retain_threshold: float = 0.55,
        duplicate_threshold: float = 0.97, recency_half_life_days: float = 30.0,
    ) -> None:
        for name, value in (
            ("retain_threshold", retain_threshold),
            ("duplicate_threshold", duplicate_threshold),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be in [0, 1]")
            if not math.isfinite(float(value)) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if (isinstance(recency_half_life_days, bool)
            or not isinstance(recency_half_life_days, (int, float))
            or not math.isfinite(float(recency_half_life_days))
            or recency_half_life_days <= 0):
            raise ValueError("recency_half_life_days must be positive and finite")
        self.retain_threshold = float(retain_threshold)
        self.duplicate_threshold = float(duplicate_threshold)
        self.recency_half_life_days = float(recency_half_life_days)
        self._reinforcements: dict[tuple[str, str], int] = {}

    def reinforcement_count(self, tenant_id: str, entry_id: str) -> int:
        return self._reinforcements.get((tenant_id, entry_id), 0)

    def consolidate(
        self, candidate: MemoryCandidate, store: TenantNeuralMemoryStore, *,
        now: datetime | None = None,
    ) -> ConsolidationResult:
        if not isinstance(candidate, MemoryCandidate):
            raise TypeError("candidate must be a MemoryCandidate")
        if not isinstance(store, TenantNeuralMemoryStore):
            raise TypeError("store must be a TenantNeuralMemoryStore")
        if candidate.rights_verified is not True:
            raise PermissionError("memory consolidation requires verified usage rights")
        if candidate.key.numel() != store.width:
            raise ValueError("candidate width does not match memory store")
        now = now or datetime.now(timezone.utc)
        if not isinstance(now, datetime) or now.tzinfo is None:
            raise ValueError("now must be timezone-aware")
        now = now.astimezone(timezone.utc)
        age_days = max(0.0, (now - candidate.occurred_at).total_seconds() / 86400.0)
        recency = 2.0 ** (-age_days / self.recency_half_life_days)
        repetition = 1.0 - math.exp(-candidate.support_count / 3.0)
        score = (
            0.35 * candidate.salience
            + 0.25 * candidate.confidence
            + 0.20 * repetition
            + 0.20 * recency
        )

        existing = store.entries_for_tenant(candidate.tenant_id)
        if existing:
            keys = torch.stack([item.key for item in existing])
            query = candidate.key.detach().to(device="cpu", dtype=torch.float32)
            similarities = torch.nn.functional.cosine_similarity(keys, query.unsqueeze(0), dim=-1)
            best_index = int(torch.argmax(similarities).item())
            similarity = float(similarities[best_index])
            if similarity >= self.duplicate_threshold:
                matched = existing[best_index]
                counter_key = (candidate.tenant_id, matched.entry_id)
                self._reinforcements[counter_key] = self._reinforcements.get(counter_key, 0) + candidate.support_count
                return ConsolidationResult(
                    ConsolidationAction.REINFORCED, score, matched.entry_id,
                    "near-duplicate evidence reinforces an existing tenant memory; stored vectors unchanged",
                )

        if candidate.protected or score >= self.retain_threshold:
            store.add(NeuralMemoryEntry(
                entry_id=candidate.entry_id, tenant_id=candidate.tenant_id,
                key=candidate.key, value=candidate.value, source=candidate.source,
                license_id=candidate.license_id, rights_verified=True,
            ))
            return ConsolidationResult(
                ConsolidationAction.RETAINED, score, None,
                "unique verified experience met retention policy",
            )
        return ConsolidationResult(
            ConsolidationAction.DEFERRED, score, None,
            "verified experience did not meet retention threshold",
        )
