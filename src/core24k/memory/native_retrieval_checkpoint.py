"""Atomic, approval-gated checkpoint lifecycle for native retrieval models.

Training remains separate from promotion. This module persists tensor-only
state and provenance, verifies exact architecture/tokenizer metadata, and
requires a trusted operator approval callback before enabling inference.
"""
from __future__ import annotations

import hashlib
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping

import torch

from core24k.memory.native_retrieval_models import NativeMemoryReranker
from core24k.models.text_encoder import NativeTextEncoder

SCHEMA = "24k-native-retrieval-checkpoint-v1"


def _metadata(value: Mapping[str, Any]) -> dict[str, Any]:
    required = (
        "checkpoint_id", "approval_record_id", "tokenizer_id",
        "tokenizer_vocab_size", "pad_token_id", "training_dataset_id",
        "evaluation_dataset_id", "evaluation_report_sha256",
        "quality_gate_passed", "consent_record_ids", "reranker_included",
    )
    if not isinstance(value, Mapping):
        raise TypeError("retrieval checkpoint metadata must be a mapping")
    clean = dict(value)
    def primitive(item: Any) -> bool:
        if item is None or type(item) in (str, int, bool):
            return True
        if type(item) is float:
            return math.isfinite(item)
        if isinstance(item, list):
            return all(primitive(child) for child in item)
        if isinstance(item, dict):
            return all(isinstance(key, str) and primitive(child) for key, child in item.items())
        return False
    if not primitive(clean):
        raise ValueError("retrieval checkpoint metadata must contain JSON-like primitive values only")
    for key in required:
        if key not in clean:
            raise ValueError(f"retrieval checkpoint metadata missing {key}")
    for key in ("checkpoint_id", "approval_record_id", "tokenizer_id",
                "training_dataset_id", "evaluation_dataset_id"):
        if not isinstance(clean[key], str) or not clean[key].strip():
            raise ValueError(f"{key} must be a non-empty string")
    for key in ("tokenizer_vocab_size", "pad_token_id"):
        if type(clean[key]) is not int or clean[key] < 0:
            raise ValueError(f"{key} must be a non-negative integer")
    if clean["tokenizer_vocab_size"] < 1 or clean["pad_token_id"] >= clean["tokenizer_vocab_size"]:
        raise ValueError("tokenizer PAD ID must be inside a non-empty vocabulary")
    if clean["training_dataset_id"] == clean["evaluation_dataset_id"]:
        raise ValueError("training and evaluation datasets must be distinct")
    digest = clean["evaluation_report_sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("evaluation_report_sha256 must be a lowercase SHA-256 digest")
    if clean["quality_gate_passed"] is not True:
        raise PermissionError("retrieval checkpoint has not passed its independent quality gate")
    if type(clean["reranker_included"]) is not bool:
        raise ValueError("reranker_included must be an explicit boolean")
    consents = clean["consent_record_ids"]
    if not isinstance(consents, list) or not consents or any(not isinstance(x, str) or not x.strip() for x in consents):
        raise ValueError("retrieval checkpoint requires explicit consent/provenance references")
    if len(consents) != len(set(consents)):
        raise ValueError("consent/provenance references must be unique")
    return clean


def _architecture(model: NativeTextEncoder, reranker: NativeMemoryReranker | None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "dense": {
            "id": model.architecture_id, "revision": model.architecture_revision,
            "vocab_size": model.vocab_size, "width": model.width,
            "context_dim": model.context_dim,
            "max_sequence_length": model.max_sequence_length,
            "pad_token_id": model.pad_token_id,
            "depth": len(model.transformer.layers),
            "heads": model.transformer.layers[0].self_attn.num_heads,
        },
        "reranker": None,
    }
    if reranker is not None:
        if reranker.text_encoder is model:
            raise ValueError("dense and reranker checkpoints must use independent encoders")
        first = reranker.scorer[1]
        result["reranker"] = {
            "id": reranker.architecture_id,
            "revision": reranker.architecture_revision,
            "hidden_dim": first.out_features,
            "text_encoder": {
                "id": reranker.text_encoder.architecture_id,
                "revision": reranker.text_encoder.architecture_revision,
                "vocab_size": reranker.text_encoder.vocab_size,
                "width": reranker.text_encoder.width,
                "context_dim": reranker.text_encoder.context_dim,
                "max_sequence_length": reranker.text_encoder.max_sequence_length,
                "pad_token_id": reranker.text_encoder.pad_token_id,
                "depth": len(reranker.text_encoder.transformer.layers),
                "heads": reranker.text_encoder.transformer.layers[0].self_attn.num_heads,
            },
        }
    return result


def _state_digest(*states: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for index, state in enumerate(states):
        for name, tensor in sorted(state.items()):
            value = tensor.detach().to(device="cpu").contiguous()
            digest.update(f"{index}:{name}:{value.dtype}:{tuple(value.shape)}".encode("utf-8"))
            digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _validated_state(state: Any, model: torch.nn.Module, label: str) -> dict[str, torch.Tensor]:
    if not isinstance(state, Mapping) or not state:
        raise ValueError(f"{label} state dictionary is missing")
    expected = model.state_dict()
    if set(state) != set(expected):
        raise ValueError(f"{label} state keys do not match the instantiated architecture")
    clean: dict[str, torch.Tensor] = {}
    for name, reference in expected.items():
        value = state[name]
        if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
            raise ValueError(f"{label} parameter {name} is not a dense tensor")
        if value.shape != reference.shape or value.dtype != reference.dtype:
            raise ValueError(f"{label} parameter {name} shape or dtype mismatch")
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise ValueError(f"{label} parameter {name} contains non-finite values")
        clean[name] = value
    return clean


def save_native_retrieval_checkpoint(
    path: str | Path, dense_model: NativeTextEncoder, *,
    metadata: Mapping[str, Any],
    reranker_model: NativeMemoryReranker | None = None,
) -> str:
    """Atomically persist dense/reranker states; return their combined state digest."""
    meta = _metadata(metadata)
    if not isinstance(dense_model, NativeTextEncoder):
        raise TypeError("dense_model must be NativeTextEncoder")
    if meta["tokenizer_vocab_size"] != dense_model.vocab_size or meta["pad_token_id"] != dense_model.pad_token_id:
        raise ValueError("tokenizer metadata does not match dense encoder")
    if (reranker_model is not None) is not meta["reranker_included"]:
        raise ValueError("metadata reranker_included does not match supplied reranker")
    if reranker_model is not None:
        if not isinstance(reranker_model, NativeMemoryReranker):
            raise TypeError("reranker_model must be NativeMemoryReranker")
        if reranker_model.text_encoder.vocab_size != meta["tokenizer_vocab_size"] or reranker_model.text_encoder.pad_token_id != meta["pad_token_id"]:
            raise ValueError("tokenizer metadata does not match reranker encoder")
    dense_state = {k: v.detach().cpu().clone() for k, v in dense_model.state_dict().items()}
    reranker_state = None if reranker_model is None else {
        k: v.detach().cpu().clone() for k, v in reranker_model.state_dict().items()
    }
    fingerprint = _state_digest(dense_state, *(() if reranker_state is None else (reranker_state,)))
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": SCHEMA, "architecture": _architecture(dense_model, reranker_model),
        "metadata": meta, "state_sha256": fingerprint,
        "dense_state": dense_state, "reranker_state": reranker_state,
    }
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp", dir=destination.parent)
    os.close(fd)
    try:
        torch.save(payload, temporary)
        with open(temporary, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
        directory_fd = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return fingerprint


def load_approved_native_retrieval_checkpoint(
    path: str | Path, dense_model: NativeTextEncoder, *,
    tokenizer: object, expected_metadata: Mapping[str, Any],
    approval_record_id: str,
    approval_verifier: Callable[[Mapping[str, Any], str], bool],
    reranker_model: NativeMemoryReranker | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Verify provenance, approval, architecture and tensors before strict loading."""
    if not isinstance(approval_record_id, str) or not approval_record_id.strip():
        raise PermissionError("an explicit retrieval checkpoint approval is required")
    if not callable(approval_verifier):
        raise TypeError("a trusted retrieval approval verifier is required")
    expected = _metadata(expected_metadata)
    if getattr(tokenizer, "TOKENIZER_ID", None) != expected["tokenizer_id"]:
        raise ValueError("tokenizer identity does not match retrieval checkpoint")
    if getattr(tokenizer, "vocab_size", None) != expected["tokenizer_vocab_size"] or getattr(tokenizer, "PAD_ID", None) != expected["pad_token_id"]:
        raise ValueError("tokenizer vocabulary or PAD ID does not match retrieval checkpoint")
    if expected["tokenizer_vocab_size"] != dense_model.vocab_size or expected["pad_token_id"] != dense_model.pad_token_id:
        raise ValueError("dense model tokenizer configuration mismatch")
    if (reranker_model is not None) is not expected["reranker_included"]:
        raise ValueError("reranker deployment configuration mismatch")
    try:
        payload = torch.load(path, map_location=map_location, weights_only=True)
    except TypeError as exc:
        raise RuntimeError("safe weights_only checkpoint loading is required") from exc
    if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
        raise ValueError("unsupported native retrieval checkpoint schema")
    metadata = _metadata(payload.get("metadata", {}))
    if metadata != expected or metadata["approval_record_id"] != approval_record_id:
        raise PermissionError("retrieval checkpoint provenance or approval ID mismatch")
    if approval_verifier(metadata, approval_record_id) is not True:
        raise PermissionError("retrieval checkpoint approval could not be verified")
    if payload.get("architecture") != _architecture(dense_model, reranker_model):
        raise ValueError("retrieval checkpoint architecture does not match instantiated models")
    dense_state = _validated_state(payload.get("dense_state"), dense_model, "dense encoder")
    reranker_state = payload.get("reranker_state")
    states = [dense_state]
    if reranker_model is not None:
        reranker_state = _validated_state(reranker_state, reranker_model, "reranker")
        states.append(reranker_state)
    elif reranker_state is not None:
        raise ValueError("checkpoint contains a reranker but deployment did not configure one")
    fingerprint = _state_digest(*states)
    if payload.get("state_sha256") != fingerprint:
        raise PermissionError("retrieval checkpoint state digest mismatch")
    # Readiness is enabled only after all metadata, approval and tensor checks pass.
    dense_model.load_state_dict(dense_state, strict=True)
    dense_model.eval()
    if reranker_model is not None:
        reranker_model.load_state_dict(reranker_state, strict=True)
        reranker_model.eval()
    return {**metadata, "state_sha256": fingerprint, "checkpoint_loaded": True}
