"""Fail-closed registry for explicitly installed model artifacts."""
from __future__ import annotations
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any
from core24k.contracts import Engine, EngineCapabilities, TaskType
from core24k.factory.manifest import ModelManifest
from core24k.pipeline.compatibility import PipelineCompatibilitySpec, validate_image_stack
from .checkpoints import CheckpointLoadReport, VerifiedCheckpointLoader


def validate_engine_pipeline_binding(
    engine: Engine, *, model: Any, autoencoder: Any, text_encoder: Any,
    compatibility: PipelineCompatibilitySpec,
) -> None:
    pipeline = getattr(engine, "pipeline", None)
    if pipeline is None:
        raise ValueError("verified Flow-DiT engine must expose its loaded pipeline")
    if getattr(pipeline, "model", None) is not model:
        raise ValueError("engine pipeline is not bound to the verified Flow-DiT model")
    if getattr(pipeline, "autoencoder", None) is not autoencoder:
        raise ValueError("engine pipeline is not bound to the verified VAE")
    if getattr(pipeline, "text_encoder", None) is not text_encoder:
        raise ValueError("engine pipeline is not bound to the verified text encoder")
    if getattr(pipeline, "compatibility", None) != compatibility:
        raise ValueError("engine pipeline compatibility contract does not match registry")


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
    """In-process registry; only approved, checksum-verified models are schedulable."""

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
        if sha256_file(path).lower() != manifest.checkpoint_sha256.lower():
            raise PermissionError("checkpoint checksum does not match approved manifest")
        info = engine.info
        capabilities = getattr(engine, "capabilities", None)
        if not isinstance(capabilities, EngineCapabilities):
            raise TypeError("engine must expose an explicit EngineCapabilities report")
        if capabilities.modality is not info.modality:
            raise ValueError("engine capability modality does not match model info")
        if set(capabilities.tasks) != set(info.tasks):
            raise ValueError("engine capability tasks do not match model info")
        if info.model_id != manifest.model_id or info.version != manifest.version:
            raise ValueError("engine identity does not match model manifest")
        if set(info.tasks) != set(manifest.tasks):
            raise ValueError("engine task declarations do not match model manifest")
        if info.resources != manifest.resources:
            raise ValueError("engine resource requirements do not match approved manifest")
        if any(not engine.supports(task) for task in manifest.tasks):
            raise ValueError("engine does not support every declared task")
        record = RegisteredModel(manifest, str(path), engine, enabled)
        with self._lock:
            if manifest.model_id in self._models:
                raise ValueError("model id is already registered")
            self._models[manifest.model_id] = record
        return record

    def register_loaded_flow_dit(
        self, manifest: ModelManifest, checkpoint_path: str | Path, engine: Engine, *,
        model: Any, autoencoder: Any, text_encoder: Any,
        compatibility: PipelineCompatibilitySpec,
        loader: VerifiedCheckpointLoader | None = None, enabled: bool = True,
    ) -> tuple[RegisteredModel, CheckpointLoadReport]:
        if compatibility.model_id != manifest.model_id:
            raise ValueError("compatibility model identity does not match manifest")
        if compatibility.model_version != manifest.version:
            raise ValueError("compatibility model version does not match manifest")
        if compatibility.checkpoint_sha256.lower() != manifest.checkpoint_sha256.lower():
            raise ValueError("compatibility checksum does not match manifest")
        report = (loader or VerifiedCheckpointLoader()).load_flow_dit(
            checkpoint_path, model=model, manifest=manifest
        )
        validate_image_stack(model, autoencoder, text_encoder, compatibility)
        validate_engine_pipeline_binding(
            engine, model=model, autoencoder=autoencoder,
            text_encoder=text_encoder, compatibility=compatibility,
        )
        return self.register(manifest, checkpoint_path, engine, enabled=enabled), report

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

    def worker_capabilities(self, device: str) -> frozenset[str]:
        """Derive task/model tokens from enabled verified models compatible with a device."""
        if device not in {"cpu", "cuda", "mps"}:
            raise ValueError("unsupported worker device")
        tokens: set[str] = set()
        with self._lock:
            models = tuple(self._models.values())
        for record in models:
            if not record.enabled:
                continue
            requirements = record.manifest.resources
            if device not in requirements.supported_devices:
                continue
            if requirements.requires_gpu and device == "cpu":
                continue
            if any(not record.engine.supports(task) for task in record.manifest.tasks):
                continue
            tokens.add(f"model:{record.manifest.model_id}")
            tokens.add(f"modality:{record.engine.info.modality.value}")
            tokens.update(f"task:{task.value}" for task in record.manifest.tasks)
        return frozenset(tokens)

    def resource_request(
        self, request_id: str, tenant_id: str, model_id: str, task: TaskType, *,
        priority: int = 0, submitted_at: float = 0.0, max_attempts: int = 3,
    ):
        """Create placement constraints only from the registered approved manifest."""
        record = self.get(model_id)
        if not record.enabled:
            raise PermissionError("model is disabled")
        if task not in record.manifest.tasks or not record.engine.supports(task):
            raise ValueError("model does not support requested task")
        from core24k.scheduling.resources import ResourceRequest
        return ResourceRequest.for_model(
            request_id, tenant_id, model_id, task, record.manifest.resources,
            priority=priority, submitted_at=submitted_at, max_attempts=max_attempts,
        )
