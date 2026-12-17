"""Authenticated bridge from cognitive memory policy to durable storage."""
from __future__ import annotations
from datetime import datetime, timezone
from typing import Any
import math
import torch
from torch import Tensor
from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.memory.consolidation import ConsolidationAction, ConsolidationResult, MemoryCandidate
from core24k.memory.neural import NeuralMemoryBatch, NeuralMemoryEntry


class PersistentAssociativeMemory:
    """Apply retention/deduplication against a tenant-scoped durable repository."""
    def __init__(self, repository: Any, *, width: int, retain_threshold: float = 0.55,
                 duplicate_threshold: float = 0.97, recency_half_life_days: float = 30.0) -> None:
        if type(width) is not int or not 1 <= width <= 8192:
            raise ValueError("width must be an integer in [1, 8192]")
        for name, value in (("retain_threshold", retain_threshold), ("duplicate_threshold", duplicate_threshold)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be finite and in [0, 1]")
        if isinstance(recency_half_life_days, bool) or not isinstance(recency_half_life_days, (int, float)) or not math.isfinite(float(recency_half_life_days)) or recency_half_life_days <= 0:
            raise ValueError("recency_half_life_days must be positive and finite")
        if any(not callable(getattr(repository, name, None)) for name in ("add", "entries_for_tenant", "retrieve", "reinforce")):
            raise TypeError("repository does not implement the durable neural memory contract")
        self.repository, self.width = repository, width
        self.retain_threshold, self.duplicate_threshold = float(retain_threshold), float(duplicate_threshold)
        self.recency_half_life_days = float(recency_half_life_days)

    def _score(self, candidate: MemoryCandidate, now: datetime) -> float:
        age = max(0.0, (now - candidate.occurred_at).total_seconds() / 86400.0)
        recency = 2.0 ** (-age / self.recency_half_life_days)
        repetition = 1.0 - math.exp(-candidate.support_count / 3.0)
        return 0.35*candidate.salience + 0.25*candidate.confidence + 0.20*repetition + 0.20*recency

    def consolidate(self, candidate: MemoryCandidate, *, context: PrincipalContext,
                    now: datetime | None = None) -> ConsolidationResult:
        if not isinstance(candidate, MemoryCandidate):
            raise TypeError("candidate must be a MemoryCandidate")
        require_same_tenant(candidate.tenant_id, context)
        if candidate.rights_verified is not True:
            raise PermissionError("persistent memory requires verified usage rights")
        if candidate.key.numel() != self.width:
            raise ValueError("candidate width does not match persistent memory")
        now = now or datetime.now(timezone.utc)
        if not isinstance(now, datetime) or now.tzinfo is None:
            raise ValueError("now must be timezone-aware")
        now = now.astimezone(timezone.utc)
        score = self._score(candidate, now)
        existing = self.repository.entries_for_tenant(candidate.tenant_id, context)
        prior = next((entry for entry in existing if entry.entry_id == candidate.entry_id), None)
        if prior is not None:
            same_vectors = torch.equal(prior.key, candidate.key.detach().to(device="cpu", dtype=torch.float32)) and torch.equal(
                prior.value, candidate.value.detach().to(device="cpu", dtype=torch.float32)
            )
            if not same_vectors or prior.source != candidate.source or prior.license_id != candidate.license_id:
                raise ValueError("memory entry_id already exists with a different immutable payload")
            return ConsolidationResult(
                ConsolidationAction.RETAINED, score, prior.entry_id,
                "idempotent replay: the exact verified memory entry is already durable",
            )
        if existing:
            keys = torch.stack([entry.key for entry in existing])
            query = candidate.key.detach().to(device="cpu", dtype=torch.float32)
            similarities = torch.nn.functional.cosine_similarity(keys, query.unsqueeze(0), dim=-1)
            index = int(torch.argmax(similarities).item())
            if float(similarities[index]) >= self.duplicate_threshold:
                matched = existing[index]
                count = self.repository.reinforce(
                    matched.entry_id, amount=candidate.support_count, context=context,
                    operation_id=candidate.entry_id,
                )
                return ConsolidationResult(ConsolidationAction.REINFORCED, score, matched.entry_id,
                                           f"durable support count is now {count}; original vectors unchanged")
        if candidate.protected or score >= self.retain_threshold:
            self.repository.add(NeuralMemoryEntry(
                entry_id=candidate.entry_id, tenant_id=candidate.tenant_id, key=candidate.key,
                value=candidate.value, source=candidate.source, license_id=candidate.license_id,
                rights_verified=True,
            ), context)
            return ConsolidationResult(ConsolidationAction.RETAINED, score, None,
                                       "unique verified experience persisted in authenticated tenant")
        return ConsolidationResult(ConsolidationAction.DEFERRED, score, None,
                                   "verified experience did not meet durable retention threshold")


    def accept_experience(
        self, *, model: Any, context: PrincipalContext, entry_id: str,
        input_ids: Tensor, source: str, license_id: str, rights_verified: bool,
        salience: float, confidence: float, support_count: int,
        occurred_at: datetime, attention_mask: Tensor | None = None,
        visual_inputs: Any = None, images: Tensor | None = None,
        video_clips: Tensor | None = None,
        audio_waveforms: Tensor | None = None,
        protected: bool = False,
    ) -> ConsolidationResult:
        """Encode an accepted experience with native 24K weights and consolidate it."""
        if rights_verified is not True:
            raise PermissionError("accepted experience requires verified usage rights")
        encoder = getattr(model, "encode_memory_experience", None)
        if not callable(encoder):
            raise TypeError("model must expose native encode_memory_experience")
        if getattr(model, "width", None) != self.width:
            raise ValueError("model width does not match persistent memory width")
        tenant_id = context.tenant.tenant_id
        require_same_tenant(tenant_id, context)
        was_training = bool(model.training)
        try:
            model.eval()
            keys, values = encoder(
                input_ids, attention_mask, visual_inputs, images=images,
                video_clips=video_clips, audio_waveforms=audio_waveforms,
            )
        finally:
            model.train(was_training)
        if keys.ndim != 2 or values.shape != keys.shape or keys.shape[0] != 1:
            raise ValueError("accepted experience encoding must produce exactly one key/value pair")
        candidate = MemoryCandidate(
            entry_id=entry_id, tenant_id=tenant_id, key=keys[0].detach().cpu(),
            value=values[0].detach().cpu(), source=source, license_id=license_id,
            rights_verified=True, salience=salience, confidence=confidence,
            support_count=support_count, occurred_at=occurred_at, protected=protected,
        )
        return self.consolidate(candidate, context=context)

    def retrieve_for_experience(
        self, model: Any, input_ids: Tensor, *, context: PrincipalContext,
        attention_mask: Tensor | None = None, visual_inputs: Any = None,
        images: Tensor | None = None, video_clips: Tensor | None = None,
        audio_waveforms: Tensor | None = None, limit: int = 8,
    ) -> NeuralMemoryBatch:
        """Encode current text/visual context and retrieve matching durable memories."""
        encoder = getattr(model, "encode_memory_experience", None)
        if not callable(encoder) or getattr(model, "width", None) != self.width:
            raise TypeError("model must be a width-compatible native cognitive core")
        was_training = bool(model.training)
        try:
            model.eval()
            keys, _ = encoder(
                input_ids, attention_mask, visual_inputs, images=images,
                video_clips=video_clips, audio_waveforms=audio_waveforms,
            )
        finally:
            model.train(was_training)
        if keys.ndim != 2 or keys.shape[0] != 1:
            raise ValueError("memory retrieval currently requires exactly one context")
        return self.retrieve(keys[0].detach().cpu(), context=context, limit=limit)

    def retrieve(self, query: Tensor, *, context: PrincipalContext, limit: int = 8) -> NeuralMemoryBatch:
        if not isinstance(query, Tensor) or query.ndim != 1 or query.numel() != self.width:
            raise ValueError("query must be a vector matching persistent memory width")
        if not bool(torch.isfinite(query).all()):
            raise ValueError("query must contain only finite values")
        return self.repository.retrieve(query, tenant_id=context.tenant.tenant_id, context=context, limit=limit)

    def model_inputs(self, query: Tensor, *, context: PrincipalContext, limit: int = 8) -> dict[str, Tensor] | None:
        """Return model-ready memory tensors, or None when no memories exist."""
        batch = self.retrieve(query, context=context, limit=limit)
        if not batch.entry_ids:
            return None
        return {"memory_keys": batch.keys, "memory_values": batch.values, "memory_mask": batch.mask}
