"""Approval-gated, architecture-bound checkpoint lifecycle for native video generation."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping

import torch

from core24k.models.video_generator import NativeVideoGenerator

SCHEMA = "24k-native-video-checkpoint-v1"


def _primitive(value: Any) -> bool:
    if value is None or type(value) in (str, int, float, bool):
        return True
    if isinstance(value, list):
        return all(_primitive(item) for item in value)
    if isinstance(value, dict):
        return all(isinstance(key, str) and _primitive(item) for key, item in value.items())
    return False


def _metadata(value: Mapping[str, Any]) -> dict[str, Any]:
    required = ("checkpoint_id", "approval_record_id", "tokenizer_id", "tokenizer_vocab_size",
                "pad_token_id", "training_dataset_id", "training_steps", "evaluation_report_id",
                "quality_gate_passed", "consent_record_ids", "video_preprocessing_version",
                "identity_evaluator_id", "temporal_evaluator_id")
    result = dict(value)
    if not _primitive(result):
        raise ValueError("video checkpoint metadata must contain primitive values only")
    for key in required:
        if key not in result:
            raise ValueError(f"video checkpoint metadata missing {key}")
    for key in ("checkpoint_id", "approval_record_id", "tokenizer_id", "training_dataset_id",
                "evaluation_report_id", "video_preprocessing_version", "identity_evaluator_id",
                "temporal_evaluator_id"):
        if not isinstance(result[key], str) or not result[key].strip():
            raise ValueError(f"{key} must be a non-empty string")
    for key in ("tokenizer_vocab_size", "pad_token_id", "training_steps"):
        if type(result[key]) is not int or result[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if result["pad_token_id"] >= result["tokenizer_vocab_size"]:
        raise ValueError("PAD token ID must be inside tokenizer vocabulary")
    if result["quality_gate_passed"] is not True:
        raise PermissionError("video checkpoint has not passed the external quality gate")
    consents = result["consent_record_ids"]
    if not isinstance(consents, list) or not consents or any(not isinstance(x, str) or not x.strip() for x in consents) or len(set(consents)) != len(consents):
        raise ValueError("video checkpoint requires explicit dataset consent references")
    return result


def _architecture(model: NativeVideoGenerator) -> dict[str, Any]:
    text, vae, flow = model.text_encoder, model.autoencoder, model.video_flow
    first = flow.blocks[0]
    return {
        "generator": {"id": model.architecture_id, "revision": model.architecture_revision},
        "text": {"id": text.architecture_id, "revision": text.architecture_revision,
                 "vocab_size": text.vocab_size, "width": text.width,
                 "depth": len(text.transformer.layers),
                 "heads": text.transformer.layers[0].self_attn.num_heads,
                 "context_dim": text.context_dim, "max_sequence_length": text.max_sequence_length,
                 "pad_token_id": text.pad_token_id},
        "autoencoder": {"id": vae.architecture_id, "revision": vae.architecture_revision,
                        "latent_channels": vae.latent_channels,
                        "base_channels": vae.encoder[0].out_channels,
                        "spatial_downsample_factor": vae.spatial_downsample_factor},
        "video_flow": {"id": flow.architecture_id, "revision": flow.architecture_revision,
                       "latent_channels": flow.latent_channels, "width": flow.width,
                       "depth": len(flow.blocks), "heads": first.heads,
                       "patch_size": flow.patch_size,
                       "temporal_patch_size": flow.temporal_patch_size,
                       "context_dim": flow.text_projection.in_features},
    }


def save_native_video_checkpoint(path: str | Path, model: NativeVideoGenerator, *,
                                 metadata: Mapping[str, Any]) -> None:
    meta = _metadata(metadata)
    if meta["tokenizer_vocab_size"] != model.text_encoder.vocab_size or meta["pad_token_id"] != model.text_encoder.pad_token_id:
        raise ValueError("checkpoint tokenizer configuration does not match video text encoder")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp", dir=destination.parent)
    os.close(fd)
    try:
        torch.save({"schema": SCHEMA, "architecture": _architecture(model),
                    "metadata": meta, "state_dict": model.state_dict()}, temporary)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_approved_native_video_checkpoint(
    path: str | Path, model: NativeVideoGenerator, *, tokenizer: object,
    expected_metadata: Mapping[str, Any], approval_record_id: str,
    approval_verifier: Callable[[Mapping[str, Any], str], bool],
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    model.generation_ready = False
    if not isinstance(approval_record_id, str) or not approval_record_id.strip():
        raise PermissionError("an explicit video checkpoint approval record is required")
    if not callable(approval_verifier):
        raise TypeError("a trusted video checkpoint approval verifier is required")
    expected = _metadata(expected_metadata)
    if getattr(tokenizer, "TOKENIZER_ID", None) != expected["tokenizer_id"] or getattr(tokenizer, "vocab_size", None) != expected["tokenizer_vocab_size"] or getattr(tokenizer, "PAD_ID", None) != expected["pad_token_id"]:
        raise ValueError("tokenizer identity or configuration does not match video checkpoint")
    try:
        payload = torch.load(path, map_location=map_location, weights_only=True)
    except TypeError as exc:
        raise RuntimeError("safe weights_only checkpoint loading is required") from exc
    if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
        raise ValueError("unsupported native video checkpoint schema")
    metadata = _metadata(payload.get("metadata", {}))
    if metadata != expected or metadata["approval_record_id"] != approval_record_id:
        raise PermissionError("video checkpoint provenance or approval ID mismatch")
    if approval_verifier(metadata, approval_record_id) is not True:
        raise PermissionError("video checkpoint approval could not be verified")
    if payload.get("architecture") != _architecture(model) or not isinstance(payload.get("state_dict"), dict):
        raise ValueError("video checkpoint architecture or state dictionary mismatch")
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    model.generation_ready = True
    return metadata
