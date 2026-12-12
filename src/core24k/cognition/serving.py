from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import RLock
from typing import Callable
import torch
from core24k.auth.session import PrincipalContext
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.registry.cognitive_checkpoints import CognitiveCheckpointStore, load_active_cognitive_checkpoint
from core24k.registry.versions import CognitiveModelVersion, CognitiveModelVersionRepository
@dataclass(frozen=True)
class CognitiveModelSnapshot:
    model: NativeCognitiveCore
    version: CognitiveModelVersion
    loaded_at: str
class CognitiveServingRuntime:
    def __init__(self, *, model_factory: Callable[[], NativeCognitiveCore], model_id: str, checkpoint_store: CognitiveCheckpointStore, version_registry: CognitiveModelVersionRepository, device: torch.device | str = 'cpu') -> None:
        if not callable(model_factory) or not isinstance(model_id, str) or not model_id.strip(): raise ValueError('model_factory and model_id are required')
        self._factory,self._model_id=model_factory,model_id
        self._store,self._registry=checkpoint_store,version_registry
        self._device,self._lock=torch.device(device),RLock(); self._snapshot=None
    def reload_active(self, *, context: PrincipalContext) -> CognitiveModelSnapshot:
        model=self._factory()
        if not isinstance(model,NativeCognitiveCore): raise TypeError('model_factory must return NativeCognitiveCore')
        model.to(self._device).eval()
        record=load_active_cognitive_checkpoint(model_id=self._model_id,model=model,store=self._store,registry=self._registry,context=context)
        current=self._registry.get_active(self._model_id,context)
        if current.version!=record.version or current.checkpoint_sha256!=record.checkpoint_sha256: raise RuntimeError('active version changed during reload')
        staged=CognitiveModelSnapshot(model,record,datetime.now(timezone.utc).isoformat())
        with self._lock: self._snapshot=staged
        return staged
    def snapshot(self):
        with self._lock:
            if self._snapshot is None: raise RuntimeError('no verified cognitive model is loaded')
            return self._snapshot
    def active_version(self):
        with self._lock: return self._snapshot.version.version if self._snapshot is not None else None
