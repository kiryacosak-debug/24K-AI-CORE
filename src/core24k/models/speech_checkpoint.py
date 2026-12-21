"""Safe provenance-bound checkpoint lifecycle for native 24K CTC recognition."""
from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping

import torch

from core24k.models.cognitive_core import NativeCognitiveCore

SCHEMA = "24k-ctc-speech-checkpoint-v1"


def _primitive(value: Any) -> bool:
    if value is None or type(value) in (str, int, bool):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if isinstance(value, list):
        return all(_primitive(item) for item in value)
    if isinstance(value, dict):
        return all(isinstance(key, str) and _primitive(item) for key, item in value.items())
    return False


def _validate_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    required = (
        "checkpoint_id", "approval_record_id", "model_architecture_revision",
        "tokenizer_id", "tokenizer_vocab_size", "sample_rate", "frame_length",
        "hop_length", "training_dataset_id", "training_steps",
        "evaluation_report_id", "quality_gate_passed", "consent_record_ids",
    )
    clean = dict(metadata)
    if not _primitive(clean):
        raise ValueError("speech checkpoint metadata must contain primitive values only")
    for key in required:
        if key not in clean:
            raise ValueError(f"speech checkpoint metadata missing {key}")
    for key in ("checkpoint_id", "approval_record_id", "tokenizer_id",
                "training_dataset_id", "evaluation_report_id"):
        if not isinstance(clean[key], str) or not clean[key].strip():
            raise ValueError(f"{key} must be a non-empty string")
    for key in ("model_architecture_revision", "tokenizer_vocab_size", "sample_rate",
                "frame_length", "hop_length", "training_steps"):
        if type(clean[key]) is not int or clean[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if clean["quality_gate_passed"] is not True:
        raise PermissionError("speech checkpoint must pass external quality gates")
    consents = clean["consent_record_ids"]
    if not isinstance(consents, list) or not consents or any(not isinstance(x, str) or not x.strip() for x in consents):
        raise ValueError("speech checkpoint requires speaker/data consent references")
    return clean


def _architecture(model: NativeCognitiveCore) -> dict[str, Any]:
    audio = model.audio_encoder
    return {
        "model_revision": int(model.architecture_revision),
        "vocab_size": model.vocab_size,
        "audio_width": model.width,
        "sample_rate": audio.sample_rate,
        "frame_length": audio.frame_length,
        "hop_length": audio.hop_length,
        "max_audio_tokens": audio.max_audio_tokens,
        "audio_depth": audio.depth,
        "audio_heads": audio.heads,
        "ctc_classes": model.audio_ctc_head.out_features,
    }




def _validated_state(state: Any, module: torch.nn.Module, label: str) -> dict[str, torch.Tensor]:
    if not isinstance(state, Mapping) or not state:
        raise ValueError(f"{label} checkpoint state is missing")
    expected = module.state_dict()
    if set(state) != set(expected):
        raise ValueError(f"{label} checkpoint keys do not match the model")
    clean: dict[str, torch.Tensor] = {}
    for name, reference in expected.items():
        value = state[name]
        if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
            raise ValueError(f"{label} checkpoint tensor is invalid: {name}")
        if value.shape != reference.shape or value.dtype != reference.dtype:
            raise ValueError(f"{label} checkpoint tensor shape or dtype mismatch: {name}")
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise ValueError(f"{label} checkpoint tensor contains non-finite values: {name}")
        clean[name] = value
    return clean


def save_speech_recognition_checkpoint(
    path: str | Path, model: NativeCognitiveCore, *,
    metadata: Mapping[str, Any],
) -> None:
    meta = _validate_metadata(metadata)
    architecture = _architecture(model)
    if meta["model_architecture_revision"] != architecture["model_revision"]:
        raise ValueError("checkpoint model revision does not match CORE")
    if meta["tokenizer_vocab_size"] != model.vocab_size:
        raise ValueError("tokenizer vocabulary does not match CTC head")
    for key in ("sample_rate", "frame_length", "hop_length"):
        if meta[key] != architecture[key]:
            raise ValueError(f"speech checkpoint {key} does not match audio encoder")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": SCHEMA, "architecture": architecture, "metadata": meta,
        "audio_encoder_state": model.audio_encoder.state_dict(),
        "ctc_head_state": model.audio_ctc_head.state_dict(),
    }
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp", dir=destination.parent)
    os.close(fd)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_approved_speech_recognition_checkpoint(
    path: str | Path, model: NativeCognitiveCore, *, tokenizer: object,
    expected_metadata: Mapping[str, Any], approval_record_id: str,
    approval_verifier: Callable[[Mapping[str, Any], str], bool],
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    if not isinstance(approval_record_id, str) or not approval_record_id.strip():
        raise PermissionError("an explicit speech checkpoint approval record is required")
    if not callable(approval_verifier):
        raise TypeError("a trusted approval_verifier callback is required")
    expected = _validate_metadata(expected_metadata)
    if getattr(tokenizer, "TOKENIZER_ID", None) != expected["tokenizer_id"]:
        raise ValueError("provided tokenizer identity does not match speech checkpoint")
    if getattr(tokenizer, "vocab_size", None) != expected["tokenizer_vocab_size"]:
        raise ValueError("provided tokenizer vocabulary does not match speech checkpoint")
    try:
        payload = torch.load(path, map_location=map_location, weights_only=True)
    except TypeError as exc:
        raise RuntimeError("safe weights_only checkpoint loading is required") from exc
    if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
        raise ValueError("unsupported CTC checkpoint schema")
    metadata = _validate_metadata(payload.get("metadata", {}))
    if metadata != expected or metadata["approval_record_id"] != approval_record_id:
        raise PermissionError("CTC checkpoint provenance or approval ID mismatch")
    if approval_verifier(metadata, approval_record_id) is not True:
        raise PermissionError("CTC checkpoint approval could not be verified")
    architecture = _architecture(model)
    if payload.get("architecture") != architecture:
        raise ValueError("CTC checkpoint architecture does not match CORE")
    if metadata["model_architecture_revision"] != architecture["model_revision"]:
        raise ValueError("CTC checkpoint revision mismatch")
    if metadata["tokenizer_vocab_size"] != model.vocab_size:
        raise ValueError("CTC tokenizer vocabulary mismatch")
    for key in ("sample_rate", "frame_length", "hop_length"):
        if metadata[key] != architecture[key]:
            raise ValueError(f"CTC checkpoint {key} mismatch")
    audio_state = _validated_state(payload.get("audio_encoder_state"), model.audio_encoder, "audio encoder")
    ctc_state = _validated_state(payload.get("ctc_head_state"), model.audio_ctc_head, "CTC head")
    model.speech_recognition_ready = False
    model.audio_encoder.load_state_dict(audio_state, strict=True)
    model.audio_ctc_head.load_state_dict(ctc_state, strict=True)
    model.audio_encoder.eval()
    model.audio_ctc_head.eval()
    model.speech_recognition_ready = True
    return metadata
