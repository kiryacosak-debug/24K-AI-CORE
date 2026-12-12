"""Atomic serving snapshots for the native cognitive model."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from threading import RLock
from typing import Callable

import torch

from core24k.auth.session import PrincipalContext
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.registry.cognitive_checkpoints import (
    CognitiveCheckpointStore, load_active_cognitive_checkpoint,
)
from core24k.registry.versions import (
    CognitiveModelVersion, CognitiveModelVersionRepository,
)


@dataclass(frozen=True)
class CognitiveModelSnapshot:
    """One immutable-by-convention model/version pair held by active readers."""
    model: NativeCognitiveCore
    version: CognitiveModelVersion
    loaded_at: str


class CognitiveServingRuntime:
    """Hot-reload active cognitive weights without mutating a live model.

    Each reload constructs a fresh model, verifies the registered private
    checkpoint into that isolated instance, then atomically swaps the snapshot.
    Existing readers may finish on the prior snapshot safely.
    """

    def __init__(
        self, *, model_factory: Callable[[], NativeCognitiveCore],
        model_id: str, checkpoint_store: CognitiveCheckpointStore,
        version_registry: CognitiveModelVersionRepository,
        device: torch.device | str = "cpu",
    ) -> None:
        if not callable(model_factory):
            raise TypeError("model_factory must be callable")
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be non-empty")
        self._factory = model_factory
        self._model_id = model_id
        self._store = checkpoint_store
        self._registry = version_registry
        self._device = torch.device(device)
        self._lock = RLock()
        self._snapshot: CognitiveModelSnapshot | None = None

    def reload_active(self, *, context: PrincipalContext) -> CognitiveModelSnapshot:
        """Verify and stage the active version, then publish it atomically."""
        model = self._factory()
        if not isinstance(model, NativeCognitiveCore):
            raise TypeError("model_factory must return NativeCognitiveCore")
        model.to(self._device)
        model.eval()
        record = load_active_cognitive_checkpoint(
            model_id=self._model_id, model=model, store=self._store,
            registry=self._registry, context=context,
        )
        model.eval()
        # Detect a version change during the potentially expensive object read.
        current = self._registry.get_active(self._model_id, context)
        if current.version != record.version or current.checkpoint_sha256 != record.checkpoint_sha256:
            raise RuntimeError("active cognitive version changed during reload; retry")
        staged = CognitiveModelSnapshot(
            model=model, version=record,
            loaded_at=datetime.now(timezone.utc).isoformat(),
        )
        with self._lock:
            self._snapshot = staged
        return staged

    def snapshot(self) -> CognitiveModelSnapshot:
        """Return the currently published immutable snapshot to an inference caller."""
        with self._lock:
            if self._snapshot is None:
                raise RuntimeError("no verified cognitive model is loaded")
            return self._snapshot

    def active_version(self) -> str | None:
        with self._lock:
            return self._snapshot.version.version if self._snapshot is not None else None
