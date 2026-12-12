"""Fail-closed registry for explicitly installed model artifacts.

No downloads, model loading, or license assumptions occur here. The deployment
operator supplies an already-loaded engine and a local checkpoint path.
"""
from __future__ import annotations
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from core24k.contracts import Engine, TaskType
from core24k.factory.manifest import ModelManifest

def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    if chunk_size < 4096:
        raise ValueError("chunk_size must be at least 4096")
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()

@dataclass(frozen=True)
class RegisteredModel:
    manifest: ModelManifest
    checkpoint_path: str
    engine: Engine
    enabled: bool = True

class VerifiedModelRegistry:
    """In-process registry; registry metadata must be persisted by production deployments."""
    def __init__(self) -> None:
        self._models: dict[str, RegisteredModel] = {}
        self._lock = RLock()

    def register(self, manifest: ModelManifest, checkpoint_path: str | Path, engine: Engine, *, enabled: bool = True) -> RegisteredModel:
        ready, problems = manifest.readiness()
        if not ready:
            raise PermissionError("model manifest is not approved: " + "; ".join(problems))
        if not re.fullmatch(r"[a-fA-F0-9]{64}", manifest.checkpoint_sha256):
            raise ValueError("checkpoint SHA-256 must be a 64-character hex digest")
        path = Path(checkpoint_path).expanduser().resolve(strict=True)
        if not path.is_file():
            raise ValueError("checkpoint path must identify a regular file")
        actual = sha256_file(path)
        if actual.lower() != manifest.checkpoint_sha256.lower():
            raise PermissionError("checkpoint checksum does not match approved manifest")
        info = engine.info
        if info.model_id != manifest.model_id or info.version != manifest.version:
            raise ValueError("engine identity does not match model manifest")
        if set(info.tasks) != set(manifest.tasks):
            raise ValueError("engine task declarations do not match model manifest")
        if any(not engine.supports(task) for task in manifest.tasks):
            raise ValueError("engine does not support every declared task")
        record = RegisteredModel(manifest, str(path), engine, enabled)
        with self._lock:
            if manifest.model_id in self._models:
                raise ValueError("model id is already registered")
            self._models[manifest.model_id] = record
        return record

    def get(self, model_id: str) -> RegisteredModel:
        with self._lock:
            model = self._models.get(model_id)
            if model is None:
                raise LookupError("model is not registered")
            return model

    def resolve(self, model_id: str, task: TaskType) -> Engine:
        model = self.get(model_id)
        if not model.enabled:
            raise PermissionError("model is disabled")
        if task not in model.manifest.tasks or not model.engine.supports(task):
            raise ValueError("model does not support requested task")
        return model.engine

    def set_enabled(self, model_id: str, *, enabled: bool) -> RegisteredModel:
        with self._lock:
            current = self._models.get(model_id)
            if current is None:
                raise LookupError("model is not registered")
            updated = RegisteredModel(current.manifest, current.checkpoint_path, current.engine, enabled)
            self._models[model_id] = updated
            return updated

    def list_models(self) -> tuple[RegisteredModel, ...]:
        with self._lock:
            return tuple(self._models[key] for key in sorted(self._models))
