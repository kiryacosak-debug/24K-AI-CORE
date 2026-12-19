"""Verified private checkpoint persistence for promoted native cognitive models."""
from __future__ import annotations

import copy
import hashlib
import io
import re
from typing import Any, Mapping, Protocol
from hashlib import sha256

import torch

from core24k.auth.session import PrincipalContext
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.registry.versions import CognitiveModelVersion, CognitiveModelVersionRepository
from core24k.storage.private_assets import PrivateObjectStore
from core24k.training.cognitive_loop import _architecture_signature
from core24k.training.promotion import PromotionResult, state_dict_sha256

_MODEL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_VERSION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.+_-]{0,63}$")
_CHECKPOINT_FORMAT = "24k-native-cognitive-inference-v1"


class CognitiveCheckpointStore(Protocol):
    """Minimum private-object operations required by cognitive checkpoints."""
    def put_private(self, object_key: str, content: bytes, media_type: str) -> None: ...
    def get_private(self, object_key: str) -> bytes: ...
    def delete(self, object_key: str) -> None: ...


def _validate_identity(model_id: str, version: str) -> None:
    if not isinstance(model_id, str) or not _MODEL_ID.fullmatch(model_id):
        raise ValueError("model_id must be a bounded identifier")
    if not isinstance(version, str) or not _VERSION.fullmatch(version):
        raise ValueError("version must be a bounded version identifier")


def _checkpoint_payload(
    model: NativeCognitiveCore, *, tokenizer_fingerprint: str | None = None,
) -> dict[str, Any]:
    state = {
        name: tensor.detach().to(device="cpu").contiguous().clone()
        for name, tensor in model.state_dict().items()
    }
    for name, tensor in state.items():
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"model state contains non-finite tensor: {name}")
    return {
        "format": _CHECKPOINT_FORMAT,
        "architecture_id": model.architecture_id,
        "architecture_revision": model.architecture_revision,
        "architecture_config": _architecture_signature(model),
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "state_sha256": state_dict_sha256(model),
        "model": state,
    }


def save_promoted_cognitive_checkpoint(
    *,
    model_id: str,
    version: str,
    promotion: PromotionResult,
    store: CognitiveCheckpointStore,
    registry: CognitiveModelVersionRepository,
    context: PrincipalContext,
    max_checkpoint_bytes: int = 2 * 1024**3,
    tokenizer_fingerprint: str | None = None,
) -> CognitiveModelVersion:
    """Persist only a promotion-approved model, then register its verified artifact.

    The artifact is written before metadata registration. If registration fails,
    the newly written object is deleted to avoid an unreferenced private object.
    This function deliberately does not activate the version; activation is a
    separate explicit operation.
    """
    _validate_identity(model_id, version)
    if type(max_checkpoint_bytes) is not int or max_checkpoint_bytes <= 0:
        raise ValueError("max_checkpoint_bytes must be a positive integer")
    if tokenizer_fingerprint is not None and (
        not isinstance(tokenizer_fingerprint, str)
        or not re.fullmatch(r"[0-9a-f]{64}", tokenizer_fingerprint)
    ):
        raise ValueError("tokenizer_fingerprint must be a lowercase SHA-256 digest")
    if not isinstance(promotion, PromotionResult) or not promotion.promoted or promotion.reasons:
        raise PermissionError("only a promotion-approved candidate can be checkpointed")
    model = promotion.active_model
    if not isinstance(model, NativeCognitiveCore):
        raise TypeError("promotion result must contain a NativeCognitiveCore")
    if state_dict_sha256(model) != promotion.candidate_sha256:
        raise PermissionError("candidate state changed after promotion evaluation")

    payload = _checkpoint_payload(model, tokenizer_fingerprint=tokenizer_fingerprint)
    stream = io.BytesIO()
    torch.save(payload, stream)
    content = stream.getvalue()
    if not content or len(content) > max_checkpoint_bytes:
        raise ValueError("serialized cognitive checkpoint is empty or exceeds size limit")
    checkpoint_digest = sha256(content).hexdigest()
    tenant_namespace = hashlib.sha256(context.tenant.tenant_id.encode("utf-8")).hexdigest()[:24]
    object_key = (
        f"private/{tenant_namespace}/cognitive-models/{model_id}/{version}/"
        f"{checkpoint_digest}.pt"
    )
    store.put_private(object_key, content, "application/vnd.24k.cognitive-checkpoint")
    try:
        return registry.register_promoted(
            model_id, version, object_key, checkpoint_digest, promotion, context,
        )
    except Exception:
        try:
            store.delete(object_key)
        except Exception:
            pass
        raise


def load_active_cognitive_checkpoint(
    *,
    model_id: str,
    model: NativeCognitiveCore,
    store: CognitiveCheckpointStore,
    registry: CognitiveModelVersionRepository,
    context: PrincipalContext,
    max_checkpoint_bytes: int = 2 * 1024**3,
    expected_tokenizer_fingerprint: str | None = None,
) -> CognitiveModelVersion:
    """Load the tenant's active model only after artifact, architecture and state checks."""
    _validate_identity(model_id, "active")
    if not isinstance(model, NativeCognitiveCore):
        raise TypeError("model must be a NativeCognitiveCore")
    if type(max_checkpoint_bytes) is not int or max_checkpoint_bytes <= 0:
        raise ValueError("max_checkpoint_bytes must be a positive integer")
    record = registry.get_active(model_id, context)
    if record.architecture_id != model.architecture_id:
        raise ValueError("active checkpoint architecture ID does not match model")
    if record.architecture_revision != model.architecture_revision:
        raise ValueError("active checkpoint architecture revision does not match model")
    content = store.get_private(record.artifact_ref)
    if not isinstance(content, bytes) or not content or len(content) > max_checkpoint_bytes:
        raise ValueError("active cognitive checkpoint is empty or exceeds size limit")
    actual_digest = sha256(content).hexdigest()
    if actual_digest != record.checkpoint_sha256:
        raise PermissionError("active cognitive checkpoint checksum mismatch")

    try:
        payload = torch.load(io.BytesIO(content), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError("checkpoint failed restricted weights-only decoding") from exc
    if not isinstance(payload, Mapping) or payload.get("format") != _CHECKPOINT_FORMAT:
        raise ValueError("unsupported native cognitive checkpoint format")
    if expected_tokenizer_fingerprint is not None and (
        not isinstance(expected_tokenizer_fingerprint, str)
        or not re.fullmatch(r"[0-9a-f]{64}", expected_tokenizer_fingerprint)
    ):
        raise ValueError("expected_tokenizer_fingerprint must be a lowercase SHA-256 digest")
    if (
        expected_tokenizer_fingerprint is not None
        and payload.get("tokenizer_fingerprint") != expected_tokenizer_fingerprint
    ):
        raise ValueError("checkpoint tokenizer fingerprint does not match the requested tokenizer")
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

    # Stage into an isolated copy first. A corrupted registry state must never
    # partially overwrite the currently serving model.
    staged = copy.deepcopy(model)
    staged.load_state_dict(state, strict=True)
    if state_dict_sha256(staged) != record.candidate_sha256:
        raise PermissionError("loaded model state hash does not match registered candidate")
    model.load_state_dict(staged.state_dict(), strict=True)
    return record
