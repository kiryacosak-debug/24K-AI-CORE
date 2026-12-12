"""Explicit, compare-and-swap promotion ledger for evaluated CORE versions.

This module changes only the active-version pointer in its store. It does not
load checkpoints, route inference traffic, deploy infrastructure, or modify
model weights. Production adapters must persist the same atomic contract.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from threading import RLock
from typing import Protocol

from core24k.evaluation.revision_gate import CandidateStatus, RevisionGateResult


_SHA256 = re.compile(r"^[a-fA-F0-9]{64}$")
_VERSION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,127}$")


@dataclass(frozen=True)
class PromotionRequest:
    model_id: str
    candidate_id: str
    expected_active_version: str
    candidate_version: str
    checkpoint_sha256: str
    evaluation_id: str
    gate_result: RevisionGateResult
    approved_by: str
    approval_id: str


@dataclass(frozen=True)
class PromotionRecord:
    model_id: str
    candidate_id: str
    previous_version: str
    active_version: str
    checkpoint_sha256: str
    evaluation_id: str
    approved_by: str
    approval_id: str


class ActiveVersionStore(Protocol):
    def get_active(self, model_id: str) -> str: ...
    def compare_and_swap(
        self, model_id: str, *, expected_version: str, new_version: str
    ) -> bool: ...


class InMemoryActiveVersionStore:
    """Thread-safe test/reference store; not durable across process restarts."""

    def __init__(self) -> None:
        self._active: dict[str, str] = {}
        self._lock = RLock()

    def register_initial(self, model_id: str, version: str) -> None:
        if not model_id or not _VERSION.fullmatch(version):
            raise ValueError("model_id and valid initial version are required")
        with self._lock:
            if model_id in self._active:
                raise ValueError("an active version is already registered")
            self._active[model_id] = version

    def get_active(self, model_id: str) -> str:
        with self._lock:
            try:
                return self._active[model_id]
            except KeyError as exc:
                raise LookupError("model has no active version") from exc

    def compare_and_swap(
        self, model_id: str, *, expected_version: str, new_version: str
    ) -> bool:
        with self._lock:
            if self._active.get(model_id) != expected_version:
                return False
            self._active[model_id] = new_version
            return True


class ControlledPromoter:
    """Promote only eligible, explicitly approved candidates against current head."""

    def __init__(self, store: ActiveVersionStore) -> None:
        self._store = store

    def promote(self, request: PromotionRequest) -> PromotionRecord:
        if not isinstance(request, PromotionRequest):
            raise TypeError("request must be a PromotionRequest")
        for field in ("model_id", "candidate_id", "evaluation_id", "approved_by", "approval_id"):
            value = getattr(request, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} is required")
        if not _VERSION.fullmatch(request.expected_active_version):
            raise ValueError("expected_active_version is invalid")
        if not _VERSION.fullmatch(request.candidate_version):
            raise ValueError("candidate_version is invalid")
        if request.candidate_version == request.expected_active_version:
            raise ValueError("candidate version must differ from active version")
        if not _SHA256.fullmatch(request.checkpoint_sha256):
            raise ValueError("checkpoint SHA-256 must be a 64-character hex digest")
        if not isinstance(request.gate_result, RevisionGateResult):
            raise TypeError("a typed revision gate result is required")
        if request.gate_result.status is not CandidateStatus.ELIGIBLE:
            raise PermissionError("candidate is not eligible for promotion")
        if not request.gate_result.evaluated_tasks:
            raise PermissionError("promotion requires evaluated task coverage")
        current = self._store.get_active(request.model_id)
        if current != request.expected_active_version:
            raise RuntimeError("active version changed; candidate must be re-evaluated against current head")
        if not self._store.compare_and_swap(
            request.model_id,
            expected_version=request.expected_active_version,
            new_version=request.candidate_version,
        ):
            raise RuntimeError("concurrent promotion detected; active version was not changed")
        return PromotionRecord(
            model_id=request.model_id,
            candidate_id=request.candidate_id,
            previous_version=request.expected_active_version,
            active_version=request.candidate_version,
            checkpoint_sha256=request.checkpoint_sha256.lower(),
            evaluation_id=request.evaluation_id,
            approved_by=request.approved_by,
            approval_id=request.approval_id,
        )
