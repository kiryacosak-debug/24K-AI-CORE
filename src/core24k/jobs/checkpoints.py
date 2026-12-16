"""Verified native checkpoint loading.

A manifest is not accepted on its own: the checkpoint bytes are SHA-256 checked,
the architecture identity is matched, and every parameter is loaded strictly.
Only tensor/state-dict payloads are accepted (never arbitrary pickle objects).
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from core24k.jobs.native_backend import TrainedModelProof


@dataclass(frozen=True)
class LoadedNativeCheckpoint:
    model: nn.Module
    proof: TrainedModelProof
    config: dict[str, Any]


def _read_manifest(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("checkpoint manifest is missing or invalid") from exc
    if not isinstance(value, dict):
        raise ValueError("checkpoint manifest must be a JSON object")
    required = {"architecture_id", "architecture_revision", "training_steps", "sha256", "config"}
    if not required.issubset(value):
        raise ValueError("checkpoint manifest is missing required fields")
    if not isinstance(value["config"], dict):
        raise ValueError("checkpoint config must be an object")
    return value


def load_verified_checkpoint(
    checkpoint_path: str | Path,
    manifest_path: str | Path,
    *,
    model: nn.Module,
    architecture_id: str,
    architecture_revision: str,
    device: torch.device | str = "cpu",
) -> LoadedNativeCheckpoint:
    """Load a state dict only after manifest, digest and architecture verification."""
    checkpoint = Path(checkpoint_path)
    manifest = _read_manifest(Path(manifest_path))
    if manifest["architecture_id"] != architecture_id:
        raise ValueError("checkpoint architecture_id mismatch")
    if str(manifest["architecture_revision"]) != architecture_revision:
        raise ValueError("checkpoint architecture_revision mismatch")
    steps = manifest["training_steps"]
    if type(steps) is not int or steps < 1:
        raise ValueError("checkpoint must report at least one completed training step")
    expected = manifest["sha256"]
    if not isinstance(expected, str) or not re.fullmatch(r"[a-f0-9]{64}", expected):
        raise ValueError("manifest sha256 must be lowercase hexadecimal")
    digest = hashlib.sha256()
    try:
        with checkpoint.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ValueError("checkpoint file is unavailable") from exc
    actual = digest.hexdigest()
    if actual != expected:
        raise ValueError("checkpoint SHA-256 does not match manifest")
    try:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError("checkpoint is not a safe tensor-only state dict") from exc
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict) or not state or any(
        not isinstance(key, str) or not isinstance(value, torch.Tensor)
        for key, value in state.items()
    ):
        raise ValueError("checkpoint must contain a non-empty tensor state dict")
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    proof = TrainedModelProof(
        architecture_id=architecture_id,
        architecture_revision=architecture_revision,
        training_steps=steps,
        checkpoint_digest=actual,
    )
    proof.validate(
        architecture_id=architecture_id,
        architecture_revision=architecture_revision,
    )
    return LoadedNativeCheckpoint(model=model, proof=proof, config=dict(manifest["config"]))
