"""Safe, provenance-bound checkpoint lifecycle for native 24K TTS."""
from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping

import torch

from core24k.models.text_to_speech import NativeMelVocoder, NativeTextToMel

CHECKPOINT_SCHEMA = "24k-tts-checkpoint-v1"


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
        "checkpoint_id", "approval_record_id", "tokenizer_id", "tokenizer_vocab_size", "pad_token_id",
        "sample_rate", "mel_bins", "fft_size", "hop_length", "speaker_scope",
        "training_dataset_id", "training_steps", "evaluation_report_id", "quality_gate_passed",
        "authorized_speaker_ids", "consent_record_ids",
    )
    clean = dict(metadata)
    if not _primitive(clean):
        raise ValueError("checkpoint metadata must contain JSON-like primitive values only")
    for key in required:
        if key not in clean:
            raise ValueError(f"TTS checkpoint metadata missing {key}")
    for key in ("checkpoint_id", "approval_record_id", "tokenizer_id", "speaker_scope", "training_dataset_id", "evaluation_report_id"):
        if not isinstance(clean[key], str) or not clean[key].strip():
            raise ValueError(f"{key} must be a non-empty string")
    for key in ("tokenizer_vocab_size", "pad_token_id", "sample_rate", "mel_bins", "fft_size", "hop_length"):
        if type(clean[key]) is not int or clean[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if type(clean["training_steps"]) is not int or clean["training_steps"] <= 0:
        raise ValueError("training_steps must be a positive integer")
    if clean["quality_gate_passed"] is not True:
        raise PermissionError("TTS checkpoint must pass its external quality gate before approval")
    if clean["fft_size"] < clean["hop_length"]:
        raise ValueError("fft_size must be greater than or equal to hop_length")
    speaker_ids = clean["authorized_speaker_ids"]
    if not isinstance(speaker_ids, list) or not speaker_ids or any(type(x) is not int or x < 0 for x in speaker_ids):
        raise ValueError("authorized_speaker_ids must be non-empty non-negative integers")
    if len(set(speaker_ids)) != len(speaker_ids):
        raise ValueError("authorized_speaker_ids must be unique")
    consent_ids = clean["consent_record_ids"]
    if not isinstance(consent_ids, list) or not consent_ids or any(not isinstance(x, str) or not x.strip() for x in consent_ids):
        raise ValueError("consent_record_ids must contain non-empty strings")
    return clean


def _architecture(acoustic_model: NativeTextToMel, vocoder: NativeMelVocoder) -> dict[str, Any]:
    return {
        "acoustic": {
            "id": acoustic_model.architecture_id,
            "revision": acoustic_model.architecture_revision,
            "vocab_size": acoustic_model.vocab_size,
            "mel_bins": acoustic_model.mel_bins,
            "width": acoustic_model.width,
            "depth": acoustic_model.depth,
            "heads": acoustic_model.heads,
            "max_text_tokens": acoustic_model.max_text_tokens,
            "max_mel_frames": acoustic_model.max_mel_frames,
            "pad_token_id": acoustic_model.pad_token_id,
            "speaker_count": acoustic_model.speaker_embedding.num_embeddings,
        },
        "vocoder": {
            "id": vocoder.architecture_id,
            "revision": vocoder.architecture_revision,
            "mel_bins": vocoder.mel_bins,
            "channels": vocoder.channels,
            "upsample_factors": list(vocoder.upsample_factors),
        },
    }


def _validate_model_match(
    metadata: Mapping[str, Any], acoustic_model: NativeTextToMel,
    vocoder: NativeMelVocoder,
) -> None:
    if metadata["tokenizer_vocab_size"] != acoustic_model.vocab_size:
        raise ValueError("tokenizer vocabulary size does not match acoustic model")
    if metadata["pad_token_id"] != acoustic_model.pad_token_id:
        raise ValueError("tokenizer PAD ID does not match acoustic model")
    if metadata["mel_bins"] != acoustic_model.mel_bins or metadata["mel_bins"] != vocoder.mel_bins:
        raise ValueError("mel-bin metadata does not match both TTS modules")
    if metadata["hop_length"] != int(torch.tensor(vocoder.upsample_factors).prod().item()):
        raise ValueError("mel hop length must equal the vocoder upsampling product")
    if any(x >= acoustic_model.speaker_embedding.num_embeddings for x in metadata["authorized_speaker_ids"]):
        raise ValueError("authorized speaker ID is outside model speaker table")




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


def save_tts_checkpoint(
    path: str | Path, acoustic_model: NativeTextToMel, vocoder: NativeMelVocoder,
    *, metadata: Mapping[str, Any],
) -> None:
    """Atomically save model weights and primitive, rights-aware provenance."""
    meta = _validate_metadata(metadata)
    _validate_model_match(meta, acoustic_model, vocoder)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": CHECKPOINT_SCHEMA,
        "architecture": _architecture(acoustic_model, vocoder),
        "metadata": meta,
        "acoustic_state": acoustic_model.state_dict(),
        "vocoder_state": vocoder.state_dict(),
    }
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp", dir=destination.parent)
    os.close(fd)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_approved_tts_checkpoint(
    path: str | Path, acoustic_model: NativeTextToMel, vocoder: NativeMelVocoder,
    *, expected_metadata: Mapping[str, Any], approval_record_id: str,
    approval_verifier: Callable[[Mapping[str, Any], str], bool],
    map_location: str | torch.device = "cpu",
) -> tuple[dict[str, Any], frozenset[int]]:
    """Load tensor-only state safely; readiness is enabled only after all gates pass."""
    if not isinstance(approval_record_id, str) or not approval_record_id.strip():
        raise PermissionError("an explicit checkpoint approval record is required")
    if not callable(approval_verifier):
        raise TypeError("a trusted approval_verifier callback is required")
    expected = _validate_metadata(expected_metadata)
    try:
        payload = torch.load(path, map_location=map_location, weights_only=True)
    except TypeError as exc:
        raise RuntimeError("this PyTorch version lacks safe weights_only checkpoint loading") from exc
    if not isinstance(payload, dict) or payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("unsupported TTS checkpoint schema")
    metadata = _validate_metadata(payload.get("metadata", {}))
    if metadata != expected:
        raise PermissionError("checkpoint provenance/configuration does not match deployment expectations")
    if metadata["approval_record_id"] != approval_record_id:
        raise PermissionError("approval record ID does not match checkpoint metadata")
    if approval_verifier(metadata, approval_record_id) is not True:
        raise PermissionError("checkpoint approval could not be verified by the trusted registry")
    _validate_model_match(metadata, acoustic_model, vocoder)
    if payload.get("architecture") != _architecture(acoustic_model, vocoder):
        raise ValueError("checkpoint architecture does not match instantiated TTS models")
    acoustic_state = _validated_state(payload.get("acoustic_state"), acoustic_model, "acoustic model")
    vocoder_state = _validated_state(payload.get("vocoder_state"), vocoder, "vocoder")
    acoustic_model.synthesis_ready = False
    vocoder.vocoder_ready = False
    acoustic_model.load_state_dict(acoustic_state, strict=True)
    vocoder.load_state_dict(vocoder_state, strict=True)
    acoustic_model.eval()
    vocoder.eval()
    acoustic_model.synthesis_ready = True
    vocoder.vocoder_ready = True
    return metadata, frozenset(metadata["authorized_speaker_ids"])


def load_native_speech_synthesis_service(
    path: str | Path, acoustic_model: NativeTextToMel, vocoder: NativeMelVocoder,
    *, tokenizer: object, expected_metadata: Mapping[str, Any],
    approval_record_id: str, approval_verifier: Callable[[Mapping[str, Any], str], bool], map_location: str | torch.device = "cpu",
) -> object:
    """Load a verified checkpoint and return a ready-to-inject synthesis service."""
    expected = _validate_metadata(expected_metadata)
    if getattr(tokenizer, "TOKENIZER_ID", None) != expected["tokenizer_id"]:
        raise ValueError("provided tokenizer identity does not match checkpoint")
    if getattr(tokenizer, "vocab_size", None) != expected["tokenizer_vocab_size"]:
        raise ValueError("provided tokenizer does not match checkpoint vocabulary")
    if getattr(tokenizer, "PAD_ID", None) != expected["pad_token_id"]:
        raise ValueError("provided tokenizer does not match checkpoint PAD ID")
    metadata, speaker_ids = load_approved_tts_checkpoint(
        path, acoustic_model, vocoder, expected_metadata=expected,
        approval_record_id=approval_record_id, approval_verifier=approval_verifier,
        map_location=map_location,
    )
    from core24k.models.speech_synthesis_service import NativeSpeechSynthesisService
    return NativeSpeechSynthesisService(
        acoustic_model=acoustic_model, vocoder=vocoder, tokenizer=tokenizer,
        sample_rate=metadata["sample_rate"], authorized_speaker_ids=speaker_ids,
        checkpoint_id=metadata["checkpoint_id"], approval_record_id=approval_record_id,
    )
