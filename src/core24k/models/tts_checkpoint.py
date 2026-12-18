"""Safe, metadata-bound checkpoint save/load for native 24K TTS models."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import torch

from core24k.models.text_to_speech import NativeMelVocoder, NativeTextToMel


CHECKPOINT_SCHEMA = "24k-tts-checkpoint-v1"


def _validate_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    required = ("checkpoint_id", "tokenizer_id", "tokenizer_vocab_size", "pad_token_id", "sample_rate", "mel_bins",
                "fft_size", "hop_length", "speaker_scope", "training_dataset_id")
    clean = dict(metadata)
    for key in required:
        if key not in clean:
            raise ValueError(f"TTS checkpoint metadata missing {key}")
    for key in ("checkpoint_id", "tokenizer_id", "speaker_scope", "training_dataset_id"):
        if not isinstance(clean[key], str) or not clean[key].strip():
            raise ValueError(f"{key} must be a non-empty string")
    for key in ("tokenizer_vocab_size", "pad_token_id", "sample_rate", "mel_bins", "fft_size", "hop_length"):
        if type(clean[key]) is not int or clean[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if clean["fft_size"] < clean["hop_length"]:
        raise ValueError("fft_size must be greater than or equal to hop_length")
    speaker_ids = clean.get("authorized_speaker_ids")
    if not isinstance(speaker_ids, list) or not speaker_ids or any(type(x) is not int or x < 0 for x in speaker_ids):
        raise ValueError("authorized_speaker_ids must be a non-empty list of non-negative integers")
    if len(set(speaker_ids)) != len(speaker_ids):
        raise ValueError("authorized_speaker_ids must be unique")
    if not isinstance(clean.get("consent_record_ids"), list) or not clean["consent_record_ids"]:
        raise ValueError("consent_record_ids are required")
    if any(not isinstance(x, str) or not x.strip() for x in clean["consent_record_ids"]):
        raise ValueError("consent_record_ids must contain non-empty strings")
    return clean


def save_tts_checkpoint(
    path: str | Path, acoustic_model: NativeTextToMel, vocoder: NativeMelVocoder,
    *, metadata: Mapping[str, Any],
) -> None:
    """Atomically save state dictionaries plus primitive provenance metadata."""
    meta = _validate_metadata(metadata)
    if meta["tokenizer_vocab_size"] != acoustic_model.vocab_size:
        raise ValueError("tokenizer vocabulary size does not match acoustic model")
    if meta["pad_token_id"] != acoustic_model.pad_token_id:
        raise ValueError("tokenizer PAD ID does not match acoustic model")
    if meta["hop_length"] != int(torch.tensor(vocoder.upsample_factors).prod().item()):
        raise ValueError("mel hop length must equal the vocoder upsampling product")
    if meta["pad_token_id"] != acoustic_model.pad_token_id:
        raise ValueError("tokenizer PAD ID does not match acoustic model")
    if meta["hop_length"] != int(torch.tensor(vocoder.upsample_factors).prod().item()):
        raise ValueError("mel hop length must equal the vocoder upsampling product")
    if meta["mel_bins"] != acoustic_model.mel_bins or meta["mel_bins"] != vocoder.mel_bins:
        raise ValueError("mel-bin metadata does not match both TTS modules")
    if any(x >= acoustic_model.speaker_embedding.num_embeddings for x in meta["authorized_speaker_ids"]):
        raise ValueError("authorized speaker ID is outside model speaker table")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    architecture = {
        "acoustic": {
            "id": acoustic_model.architecture_id, "revision": acoustic_model.architecture_revision,
            "vocab_size": acoustic_model.vocab_size, "mel_bins": acoustic_model.mel_bins,
            "width": acoustic_model.width, "depth": acoustic_model.depth, "heads": acoustic_model.heads,
            "max_text_tokens": acoustic_model.max_text_tokens,
            "max_mel_frames": acoustic_model.max_mel_frames,
            "pad_token_id": acoustic_model.pad_token_id,
            "speaker_count": acoustic_model.speaker_embedding.num_embeddings,
        },
        "vocoder": {
            "id": vocoder.architecture_id, "revision": vocoder.architecture_revision,
            "mel_bins": vocoder.mel_bins, "channels": vocoder.channels,
            "upsample_factors": list(vocoder.upsample_factors),
        },
    }
    architecture = {
        "acoustic": {
            "id": acoustic_model.architecture_id, "revision": acoustic_model.architecture_revision,
            "vocab_size": acoustic_model.vocab_size, "mel_bins": acoustic_model.mel_bins,
            "width": acoustic_model.width, "depth": acoustic_model.depth, "heads": acoustic_model.heads,
            "max_text_tokens": acoustic_model.max_text_tokens,
            "max_mel_frames": acoustic_model.max_mel_frames,
            "pad_token_id": acoustic_model.pad_token_id,
            "speaker_count": acoustic_model.speaker_embedding.num_embeddings,
        },
        "vocoder": {
            "id": vocoder.architecture_id, "revision": vocoder.architecture_revision,
            "mel_bins": vocoder.mel_bins, "channels": vocoder.channels,
            "upsample_factors": list(vocoder.upsample_factors),
        },
    }
    payload = {
        "schema": CHECKPOINT_SCHEMA,
        "architecture": architecture,
        "architecture": architecture,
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
    map_location: str | torch.device = "cpu",
) -> tuple[dict[str, Any], frozenset[int]]:
    """Load weights only; mark models ready only after metadata and approval match."""
    if not isinstance(approval_record_id, str) or not approval_record_id.strip():
        raise PermissionError("an explicit checkpoint approval record is required")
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
    expected_architecture = {
        "acoustic": {
            "id": acoustic_model.architecture_id, "revision": acoustic_model.architecture_revision,
            "vocab_size": acoustic_model.vocab_size, "mel_bins": acoustic_model.mel_bins,
            "width": acoustic_model.width, "depth": acoustic_model.depth, "heads": acoustic_model.heads,
            "max_text_tokens": acoustic_model.max_text_tokens,
            "max_mel_frames": acoustic_model.max_mel_frames,
            "pad_token_id": acoustic_model.pad_token_id,
            "speaker_count": acoustic_model.speaker_embedding.num_embeddings,
        },
        "vocoder": {
            "id": vocoder.architecture_id, "revision": vocoder.architecture_revision,
            "mel_bins": vocoder.mel_bins, "channels": vocoder.channels,
            "upsample_factors": list(vocoder.upsample_factors),
        },
    }
    if payload.get("architecture") != expected_architecture:
        raise ValueError("checkpoint architecture does not match instantiated TTS models")
    expected_architecture = {
        "acoustic": {
            "id": acoustic_model.architecture_id, "revision": acoustic_model.architecture_revision,
            "vocab_size": acoustic_model.vocab_size, "mel_bins": acoustic_model.mel_bins,
            "width": acoustic_model.width, "depth": acoustic_model.depth, "heads": acoustic_model.heads,
            "max_text_tokens": acoustic_model.max_text_tokens,
            "max_mel_frames": acoustic_model.max_mel_frames,
            "pad_token_id": acoustic_model.pad_token_id,
            "speaker_count": acoustic_model.speaker_embedding.num_embeddings,
        },
        "vocoder": {
            "id": vocoder.architecture_id, "revision": vocoder.architecture_revision,
            "mel_bins": vocoder.mel_bins, "channels": vocoder.channels,
            "upsample_factors": list(vocoder.upsample_factors),
        },
    }
    if payload.get("architecture") != expected_architecture:
        raise ValueError("checkpoint architecture does not match instantiated TTS models")
    if metadata["tokenizer_vocab_size"] != acoustic_model.vocab_size:
        raise ValueError("checkpoint tokenizer vocabulary does not match acoustic model")
    if metadata["pad_token_id"] != acoustic_model.pad_token_id:
        raise ValueError("checkpoint PAD ID does not match acoustic model")
    if metadata["hop_length"] != int(torch.tensor(vocoder.upsample_factors).prod().item()):
        raise ValueError("checkpoint hop length does not match vocoder upsampling product")
    if metadata["pad_token_id"] != acoustic_model.pad_token_id:
        raise ValueError("checkpoint PAD ID does not match acoustic model")
    if metadata["hop_length"] != int(torch.tensor(vocoder.upsample_factors).prod().item()):
        raise ValueError("checkpoint hop length does not match vocoder upsampling product")
    if metadata["mel_bins"] != acoustic_model.mel_bins or metadata["mel_bins"] != vocoder.mel_bins:
        raise ValueError("checkpoint mel configuration does not match models")
    if any(x >= acoustic_model.speaker_embedding.num_embeddings for x in metadata["authorized_speaker_ids"]):
        raise ValueError("checkpoint speaker scope exceeds acoustic model speaker table")
    acoustic_model.load_state_dict(payload["acoustic_state"], strict=True)
    vocoder.load_state_dict(payload["vocoder_state"], strict=True)
    acoustic_model.eval()
    vocoder.eval()
    acoustic_model.synthesis_ready = True
    vocoder.vocoder_ready = True
    return metadata, frozenset(metadata["authorized_speaker_ids"])



def load_native_speech_synthesis_service(
    path: str | Path, acoustic_model: NativeTextToMel, vocoder: NativeMelVocoder,
    *, tokenizer: object, expected_metadata: Mapping[str, Any],
    approval_record_id: str, map_location: str | torch.device = "cpu",
) -> object:
    """Load a verified checkpoint and return the ready-to-inject synthesis service."""
    metadata, speaker_ids = load_approved_tts_checkpoint(
        path, acoustic_model, vocoder, expected_metadata=expected_metadata,
        approval_record_id=approval_record_id, map_location=map_location,
    )
    from core24k.models.speech_synthesis_service import NativeSpeechSynthesisService
    if getattr(tokenizer, "vocab_size", None) != metadata["tokenizer_vocab_size"]:
        raise ValueError("provided tokenizer does not match checkpoint vocabulary")
    if getattr(tokenizer, "PAD_ID", None) != metadata["pad_token_id"]:
        raise ValueError("provided tokenizer does not match checkpoint PAD ID")
    return NativeSpeechSynthesisService(
        acoustic_model=acoustic_model, vocoder=vocoder, tokenizer=tokenizer,
        sample_rate=metadata["sample_rate"], authorized_speaker_ids=speaker_ids,
        checkpoint_id=metadata["checkpoint_id"], approval_record_id=approval_record_id,
    )
