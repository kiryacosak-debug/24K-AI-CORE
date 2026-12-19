"""End-to-end lifecycle for tenant-scoped native cognitive model versions."""
from __future__ import annotations

import copy
import hashlib
import io
import re
import threading
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import torch

from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.registry.cognitive_checkpoints import CognitiveCheckpointStore, save_promoted_cognitive_checkpoint
from core24k.registry.versions import CognitiveModelVersion, CognitiveModelVersionRepository, ModelActivation
from core24k.training.cognitive_loop import _architecture_signature
from core24k.training.promotion import PromotionResult, state_dict_sha256


@dataclass(frozen=True)
class ActiveCognitiveModel:
    """Verified native model paired with its immutable active-version record."""
    record: CognitiveModelVersion
    model: NativeCognitiveCore


class CognitiveModelRuntime:
    """Stage, preflight, activate, serve, and roll back native cognitive checkpoints.

    Production adapters are the tenant-scoped PostgreSQL registry and private
    object store. The runtime never downloads artifacts or accepts a client-
    selected checkpoint path.
    """
    def __init__(
        self, *, store: CognitiveCheckpointStore,
        registry: CognitiveModelVersionRepository, context: PrincipalContext,
        model_factory: Callable[[CognitiveModelVersion], NativeCognitiveCore],
        max_checkpoint_bytes: int = 2 * 1024**3,
        expected_tokenizer_fingerprint: str | None = None,
    ) -> None:
        if not callable(model_factory):
            raise TypeError("model_factory must be callable")
        if type(max_checkpoint_bytes) is not int or max_checkpoint_bytes <= 0:
            raise ValueError("max_checkpoint_bytes must be a positive integer")
        if expected_tokenizer_fingerprint is not None and (
            not isinstance(expected_tokenizer_fingerprint, str)
            or not re.fullmatch(r"[0-9a-f]{64}", expected_tokenizer_fingerprint)
        ):
            raise ValueError("expected_tokenizer_fingerprint must be a lowercase SHA-256 digest")
        self.store, self.registry, self.context = store, registry, context
        self.model_factory = model_factory
        self.max_checkpoint_bytes = max_checkpoint_bytes
        self.expected_tokenizer_fingerprint = expected_tokenizer_fingerprint
        self._cache: dict[tuple[str, str, str, str], ActiveCognitiveModel] = {}
        self._lock = threading.RLock()

    def bind_tokenizer_fingerprint(self, fingerprint: str) -> None:
        """Bind this serving runtime to the exact tokenizer used by its agent."""
        if not isinstance(fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
            raise ValueError("tokenizer fingerprint must be a lowercase SHA-256 digest")
        with self._lock:
            if (
                self.expected_tokenizer_fingerprint is not None
                and self.expected_tokenizer_fingerprint != fingerprint
            ):
                raise ValueError("runtime is already bound to a different tokenizer")
            self.expected_tokenizer_fingerprint = fingerprint
            # Any model loaded before binding must be re-resolved under the new contract.
            self._cache.clear()

    def stage_candidate(
        self, *, model_id: str, version: str, promotion: PromotionResult,
        tokenizer_fingerprint: str | None = None,
    ) -> CognitiveModelVersion:
        """Persist a gated candidate and bind it to the tokenizer that trained it."""
        selected_fingerprint = (
            tokenizer_fingerprint
            if tokenizer_fingerprint is not None
            else self.expected_tokenizer_fingerprint
        )
        if (
            self.expected_tokenizer_fingerprint is not None
            and selected_fingerprint != self.expected_tokenizer_fingerprint
        ):
            raise ValueError("candidate tokenizer does not match the serving runtime contract")
        return save_promoted_cognitive_checkpoint(
            model_id=model_id, version=version, promotion=promotion,
            store=self.store, registry=self.registry, context=self.context,
            max_checkpoint_bytes=self.max_checkpoint_bytes,
            tokenizer_fingerprint=selected_fingerprint,
        )

    def _construct_and_load(self, record: CognitiveModelVersion) -> ActiveCognitiveModel:
        require_same_tenant(record.tenant_id, self.context)
        if not record.approved:
            raise PermissionError("model version is not approved")
        model = self.model_factory(record)
        if not isinstance(model, NativeCognitiveCore):
            raise TypeError("model_factory must return a NativeCognitiveCore")
        if record.architecture_id != model.architecture_id:
            raise ValueError("registered checkpoint architecture ID does not match model factory")
        if record.architecture_revision != model.architecture_revision:
            raise ValueError("registered checkpoint architecture revision does not match model factory")
        content = self.store.get_private(record.artifact_ref)
        if not isinstance(content, bytes) or not content or len(content) > self.max_checkpoint_bytes:
            raise ValueError("cognitive checkpoint is empty or exceeds configured size limit")
        if hashlib.sha256(content).hexdigest() != record.checkpoint_sha256:
            raise PermissionError("cognitive checkpoint checksum mismatch")
        try:
            payload = torch.load(io.BytesIO(content), map_location="cpu", weights_only=True)
        except Exception as exc:
            raise ValueError("checkpoint failed restricted weights-only decoding") from exc
        if not isinstance(payload, Mapping) or payload.get("format") != "24k-native-cognitive-inference-v1":
            raise ValueError("unsupported native cognitive checkpoint format")
        if (
            self.expected_tokenizer_fingerprint is not None
            and payload.get("tokenizer_fingerprint") != self.expected_tokenizer_fingerprint
        ):
            raise ValueError("checkpoint tokenizer fingerprint does not match the serving tokenizer")
        if payload.get("architecture_id") != model.architecture_id:
            raise ValueError("checkpoint architecture ID mismatch")
        if payload.get("architecture_revision") != model.architecture_revision:
            raise ValueError("checkpoint architecture revision mismatch")
        if payload.get("architecture_config") != _architecture_signature(model):
            raise ValueError("checkpoint architecture configuration mismatch")
        state = payload.get("model")
        if not isinstance(state, Mapping) or not state:
            raise ValueError("checkpoint model state is missing")
        expected = model.state_dict()
        if set(state) != set(expected):
            raise ValueError("checkpoint state keys do not match model architecture")
        for name, reference in expected.items():
            value = state[name]
            if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
                raise ValueError(f"checkpoint tensor is invalid: {name}")
            if tuple(value.shape) != tuple(reference.shape) or value.dtype != reference.dtype:
                raise ValueError(f"checkpoint tensor shape or dtype mismatch: {name}")
            if value.is_floating_point() and not bool(torch.isfinite(value).all()):
                raise ValueError(f"checkpoint tensor contains non-finite values: {name}")
        # Validate in isolation; a bad checkpoint cannot partially mutate a
        # model that is already serving requests.
        staged = copy.deepcopy(model)
        staged.load_state_dict(state, strict=True)
        if state_dict_sha256(staged) != record.candidate_sha256:
            raise PermissionError("checkpoint state hash does not match promoted candidate")
        staged.eval()
        return ActiveCognitiveModel(record=record, model=staged)

    @staticmethod
    def _key(record: CognitiveModelVersion) -> tuple[str, str, str, str]:
        return (record.tenant_id, record.model_id, record.version, record.checkpoint_sha256)

    def _publish(self, loaded: ActiveCognitiveModel) -> None:
        record = loaded.record
        with self._lock:
            self._cache[self._key(record)] = loaded
            stale = [
                key for key in self._cache
                if key[0] == record.tenant_id and key[1] == record.model_id and key[2] != record.version
            ]
            for key in stale:
                del self._cache[key]

    def _preflight_version(self, model_id: str, version: str) -> ActiveCognitiveModel:
        versions = self.registry.list_versions(model_id, self.context)
        record = next((item for item in versions if item.version == version), None)
        if record is None:
            raise LookupError("model version is not registered for this tenant")
        return self._construct_and_load(record)

    def activate(
        self, model_id: str, version: str, *, reason: str,
        expected_active_version: str | None | object = ...,
    ) -> ModelActivation:
        """Load and verify the full candidate before the durable active-pointer CAS."""
        loaded = self._preflight_version(model_id, version)
        kwargs: dict[str, Any] = {"reason": reason, "context": self.context}
        if expected_active_version is not ...:
            kwargs["expected_active_version"] = expected_active_version
        event = self.registry.activate(model_id, version, **kwargs)
        self._publish(loaded)
        return event

    def rollback(
        self, model_id: str, target_version: str, *, reason: str,
        expected_active_version: str | None | object = ...,
    ) -> ModelActivation:
        """Preflight a known-good artifact, then atomically restore its pointer."""
        loaded = self._preflight_version(model_id, target_version)
        kwargs: dict[str, Any] = {"reason": reason, "context": self.context}
        if expected_active_version is not ...:
            kwargs["expected_active_version"] = expected_active_version
        event = self.registry.rollback(model_id, target_version, **kwargs)
        self._publish(loaded)
        return event

    def resolve_active(self, model_id: str) -> ActiveCognitiveModel:
        """Resolve only this authenticated tenant's active, hash-verified model."""
        record = self.registry.get_active(model_id, self.context)
        key = self._key(record)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                return cached
        loaded = self._construct_and_load(record)
        with self._lock:
            current = self.registry.get_active(model_id, self.context)
            if self._key(current) != key:
                raise RuntimeError("active model changed while checkpoint was loading; resolve again")
            self._cache[key] = loaded
            stale = [
                item for item in self._cache
                if item[0] == record.tenant_id and item[1] == model_id and item[2] != record.version
            ]
            for item in stale:
                del self._cache[item]
            return loaded

    def run(self, model_id: str, **model_inputs: Any) -> Any:
        """Execute one inference-only forward pass using the active native model."""
        active = self.resolve_active(model_id)
        active.model.eval()
        with torch.inference_mode():
            return active.model(**model_inputs)

    def versions(self, model_id: str) -> tuple[CognitiveModelVersion, ...]:
        return self.registry.list_versions(model_id, self.context)

    def activation_history(self, model_id: str) -> tuple[ModelActivation, ...]:
        return self.registry.history(model_id, self.context)
