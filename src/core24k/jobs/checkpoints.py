"""Verified native checkpoint loading.

A manifest is not accepted on its own: the checkpoint bytes are SHA-256 checked,
the architecture identity is matched, and every parameter is loaded strictly.
Only tensor/state-dict payloads are accepted (never arbitrary pickle objects).
"""
from __future__ import annotations

import base64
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
    manifest_signature_verified: bool = False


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


def _manifest_signing_payload(manifest: dict[str, Any]) -> bytes:
    unsigned = {
        key: value for key, value in manifest.items()
        if key != "signature"
    }
    try:
        return json.dumps(
            unsigned, sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("checkpoint manifest is not canonical JSON data") from exc


def sign_checkpoint_manifest(
    manifest: dict[str, Any], *, private_key: bytes,
) -> dict[str, Any]:
    """Sign a manifest with an Ed25519 private key held only by the training pipeline."""
    if not isinstance(manifest, dict):
        raise TypeError("manifest must be a JSON object")
    if not isinstance(private_key, bytes) or len(private_key) != 32:
        raise ValueError("Ed25519 private key must contain exactly 32 raw bytes")
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        signed = dict(manifest)
        signed["signature_algorithm"] = "ed25519"
        signed.pop("signature", None)
        signature = Ed25519PrivateKey.from_private_bytes(private_key).sign(
            _manifest_signing_payload(signed)
        )
    except ImportError as exc:
        raise RuntimeError("cryptography Ed25519 support is required for manifest signing") from exc
    signed["signature"] = base64.b64encode(signature).decode("ascii")
    return signed


def _verify_manifest_signature(
    manifest: dict[str, Any], public_key: bytes | None,
) -> bool:
    signature = manifest.get("signature")
    algorithm = manifest.get("signature_algorithm")
    if public_key is None:
        if signature is not None or algorithm is not None:
            raise ValueError("signed checkpoint manifest requires a configured trusted public key")
        return False
    if not isinstance(public_key, bytes) or len(public_key) != 32:
        raise ValueError("Ed25519 public key must contain exactly 32 raw bytes")
    if algorithm != "ed25519" or not isinstance(signature, str):
        raise ValueError("checkpoint manifest is not signed with the required Ed25519 signature")
    try:
        signature_bytes = base64.b64decode(signature, validate=True)
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        Ed25519PublicKey.from_public_bytes(public_key).verify(
            signature_bytes, _manifest_signing_payload(manifest),
        )
        return True
    except ImportError as exc:
        raise RuntimeError("cryptography Ed25519 support is required for manifest verification") from exc
    except Exception as exc:
        raise ValueError("checkpoint manifest signature verification failed") from exc


def load_verified_checkpoint(
    checkpoint_path: str | Path,
    manifest_path: str | Path,
    *,
    model: nn.Module,
    architecture_id: str,
    architecture_revision: str,
    device: torch.device | str = "cpu",
    manifest_public_key: bytes | None = None,
) -> LoadedNativeCheckpoint:
    """Load a state dict only after manifest, digest and architecture verification."""
    checkpoint = Path(checkpoint_path)
    manifest = _read_manifest(Path(manifest_path))
    signature_verified = _verify_manifest_signature(manifest, manifest_public_key)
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
    return LoadedNativeCheckpoint(
        model=model, proof=proof, config=dict(manifest["config"]),
        manifest_signature_verified=signature_verified,
    )
