"""Version-aware verified model registry with gated active-version resolution."""
from __future__ import annotations

import re
from pathlib import Path
from threading import RLock
from typing import Any

from core24k.contracts import Engine, EngineCapabilities, TaskType
from core24k.evaluation.revision_gate import RevisionGateResult
from core24k.factory.manifest import ModelManifest
from core24k.pipeline.compatibility import (
    PipelineCompatibilitySpec,
    validate_image_stack,
)
from .checkpoints import CheckpointLoadReport, VerifiedCheckpointLoader
from .models import RegisteredModel, sha256_file, validate_engine_pipeline_binding
from .promotion import (
    ActiveVersionStore,
    ControlledPromoter,
    PromotionRecord,
    PromotionRequest,
)


class VersionedModelRegistry:
    """Stores immutable candidate versions and resolves only the active version.

    The default active-version store is in-memory. Production deployments must
    inject a durable transactional store and persist candidate metadata.
    """

    def __init__(
        self,
        active_versions: ActiveVersionStore,
        *,
        loader: VerifiedCheckpointLoader | None = None,
    ) -> None:
        self._active_versions = active_versions
        self._loader = loader or VerifiedCheckpointLoader()
        self._versions: dict[tuple[str, str], RegisteredModel] = {}
        self._lock = RLock()

    def register_verified_candidate(
        self,
        manifest: ModelManifest,
        checkpoint_path: str | Path,
        engine: Engine,
        *,
        model: Any,
        autoencoder: Any,
        text_encoder: Any,
        compatibility: PipelineCompatibilitySpec,
    ) -> tuple[RegisteredModel, CheckpointLoadReport]:
        """Verify checkpoint and complete pipeline before storing an inactive candidate."""
        ready, problems = manifest.readiness()
        if not ready:
            raise PermissionError("model manifest is not approved: " + "; ".join(problems))
        if compatibility.model_id != manifest.model_id:
            raise ValueError("compatibility model identity does not match manifest")
        if compatibility.model_version != manifest.version:
            raise ValueError("compatibility model version does not match manifest")
        if compatibility.checkpoint_sha256.lower() != manifest.checkpoint_sha256.lower():
            raise ValueError("compatibility checksum does not match manifest")

        report = self._loader.load_flow_dit(
            checkpoint_path, model=model, manifest=manifest
        )
        validate_image_stack(model, autoencoder, text_encoder, compatibility)
        validate_engine_pipeline_binding(
            engine,
            model=model,
            autoencoder=autoencoder,
            text_encoder=text_encoder,
            compatibility=compatibility,
        )
        path = Path(checkpoint_path).expanduser().resolve(strict=True)
        if not path.is_file() or sha256_file(path).lower() != report.checkpoint_sha256.lower():
            raise PermissionError("candidate checkpoint changed after verified loading")

        info = engine.info
        capabilities = getattr(engine, "capabilities", None)
        if not isinstance(capabilities, EngineCapabilities):
            raise TypeError("engine must expose explicit EngineCapabilities")
        if info.model_id != manifest.model_id or info.version != manifest.version:
            raise ValueError("engine identity does not match candidate manifest")
        if capabilities.modality is not info.modality or set(capabilities.tasks) != set(info.tasks):
            raise ValueError("engine capabilities do not match engine info")
        if set(info.tasks) != set(manifest.tasks) or any(
            not engine.supports(task) for task in manifest.tasks
        ):
            raise ValueError("engine tasks do not match candidate manifest")

        record = RegisteredModel(manifest, str(path), engine, enabled=True)
        key = (manifest.model_id, manifest.version)
        with self._lock:
            if key in self._versions:
                raise ValueError("candidate model version is already registered")
            self._versions[key] = record
        return record, report

    def promote_candidate(
        self,
        request: PromotionRequest,
    ) -> PromotionRecord:
        """Promote only a registered, verified candidate with an eligible gate."""
        key = (request.model_id, request.candidate_version)
        with self._lock:
            candidate = self._versions.get(key)
        if candidate is None:
            raise LookupError("verified candidate version is not registered")
        if candidate.manifest.checkpoint_sha256.lower() != request.checkpoint_sha256.lower():
            raise PermissionError("promotion checkpoint hash does not match registered candidate")
        return ControlledPromoter(self._active_versions).promote(request)

    def register_initial_active(self, model_id: str, version: str) -> None:
        """Set an initial pointer only to a candidate already registered and verified."""
        with self._lock:
            if (model_id, version) not in self._versions:
                raise LookupError("initial active version must be registered and verified")
        register = getattr(self._active_versions, "register_initial", None)
        if not callable(register):
            raise TypeError("active version store does not support initial registration")
        register(model_id, version)

    def resolve_active(self, model_id: str, task: TaskType) -> Engine:
        version = self._active_versions.get_active(model_id)
        with self._lock:
            record = self._versions.get((model_id, version))
        if record is None:
            raise LookupError("active version has no registered verified engine")
        if not record.enabled:
            raise PermissionError("active model version is disabled")
        if task not in record.manifest.tasks or not record.engine.supports(task):
            raise ValueError("active model version does not support requested task")
        return record.engine

    def get_version(self, model_id: str, version: str) -> RegisteredModel:
        with self._lock:
            try:
                return self._versions[(model_id, version)]
            except KeyError as exc:
                raise LookupError("model version is not registered") from exc

    def list_versions(self, model_id: str) -> tuple[RegisteredModel, ...]:
        with self._lock:
            return tuple(
                self._versions[key]
                for key in sorted(self._versions)
                if key[0] == model_id
            )
