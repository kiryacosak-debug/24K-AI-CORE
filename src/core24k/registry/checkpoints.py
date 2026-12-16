"""Verified, fail-closed loader for native 24K Flow-DiT state dictionaries.

Only tensor weights are loaded. Checkpoints are streamed through SHA-256 verification,
deserialized with PyTorch's restricted weights-only loader, shape-checked against
a trusted model instance, and loaded strictly. No downloads or pickle fallback.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from ..factory.manifest import ModelManifest


@dataclass(frozen=True)
class CheckpointLoadReport:
    model_id: str
    model_version: str
    architecture_id: str
    architecture_revision: str
    checkpoint_sha256: str
    checkpoint_bytes: int
    tensor_count: int
    parameter_count: int


class VerifiedCheckpointLoader:
    def __init__(self, *, max_checkpoint_bytes: int = 20 * 1024**3) -> None:
        if max_checkpoint_bytes <= 0:
            raise ValueError("max_checkpoint_bytes must be positive")
        self.max_checkpoint_bytes = max_checkpoint_bytes

    def load_flow_dit(
        self,
        path: str | Path,
        *,
        model: Any,
        manifest: ModelManifest,
    ) -> CheckpointLoadReport:
        import torch

        ready, problems = manifest.readiness()
        if not ready:
            raise PermissionError("model manifest is not approved: " + "; ".join(problems))
        architecture_id = getattr(model, "architecture_id", None)
        architecture_revision = getattr(model, "architecture_revision", None)
        if architecture_id != "24k-flow-dit":
            raise ValueError("loader only accepts the native 24k-flow-dit architecture")
        if not architecture_revision:
            raise ValueError("model architecture revision is missing")
        if not manifest.model_id.strip() or not manifest.version.strip():
            raise ValueError("manifest model identity is required")

        checkpoint_path = Path(path).expanduser().resolve(strict=True)
        if not checkpoint_path.is_file():
            raise ValueError("checkpoint path must identify a regular file")
        with checkpoint_path.open("rb") as stream:
            file_stat = os.fstat(stream.fileno())
            if not stat.S_ISREG(file_stat.st_mode):
                raise ValueError("checkpoint must be a regular file")
            checkpoint_bytes = file_stat.st_size
            if checkpoint_bytes <= 0:
                raise ValueError("checkpoint is empty")
            if checkpoint_bytes > self.max_checkpoint_bytes:
                raise ValueError("checkpoint exceeds configured maximum size")

            def digest_open_file() -> tuple[str, int]:
                digest = hashlib.sha256()
                byte_count = 0
                stream.seek(0)
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    byte_count += len(chunk)
                    if byte_count > self.max_checkpoint_bytes:
                        raise ValueError("checkpoint exceeds configured maximum size")
                    digest.update(chunk)
                return digest.hexdigest(), byte_count

            actual_digest, hashed_bytes = digest_open_file()
            if hashed_bytes != checkpoint_bytes:
                raise PermissionError("checkpoint size changed during verification")
            if not hmac.compare_digest(actual_digest.lower(), manifest.checkpoint_sha256.lower()):
                raise PermissionError("checkpoint checksum does not match approved manifest")

            try:
                stream.seek(0)
                payload = torch.load(stream, map_location="cpu", weights_only=True)
            except Exception as exc:
                raise ValueError(
                    "checkpoint could not be decoded by the restricted weights-only loader"
                ) from exc

            # Re-hash the same open file descriptor to detect mutation during deserialization.
            final_digest, final_bytes = digest_open_file()
            if final_bytes != hashed_bytes or not hmac.compare_digest(final_digest, actual_digest):
                raise PermissionError("checkpoint changed while it was being loaded")

        if isinstance(payload, Mapping) and "model" in payload:
            state = payload["model"]
        else:
            state = payload
        if not isinstance(state, Mapping) or not state:
            raise ValueError("checkpoint must contain a non-empty state dictionary")

        expected = model.state_dict()
        expected_keys = set(expected)
        actual_keys = set(state)
        missing = sorted(expected_keys - actual_keys)
        unexpected = sorted(actual_keys - expected_keys)
        if missing or unexpected:
            raise ValueError(
                f"checkpoint state keys mismatch: missing={missing[:8]}, unexpected={unexpected[:8]}"
            )

        tensor_count = 0
        parameter_count = 0
        validated: dict[str, Any] = {}
        for name, reference in expected.items():
            value = state[name]
            if not isinstance(value, torch.Tensor):
                raise ValueError(f"checkpoint entry {name} is not a tensor")
            if value.layout != torch.strided:
                raise ValueError(f"checkpoint entry {name} must be a dense strided tensor")
            if tuple(value.shape) != tuple(reference.shape):
                raise ValueError(
                    f"checkpoint tensor shape mismatch for {name}: "
                    f"{tuple(value.shape)} != {tuple(reference.shape)}"
                )
            if value.is_floating_point() and not torch.isfinite(value).all().item():
                raise ValueError(f"checkpoint tensor {name} contains NaN or infinity")
            validated[name] = value
            tensor_count += 1
            parameter_count += value.numel()

        # Strict load only after every tensor has passed validation.
        model.load_state_dict(validated, strict=True)
        model.checkpoint_sha256 = actual_digest
        model.checkpoint_model_id = manifest.model_id
        model.checkpoint_model_version = manifest.version
        return CheckpointLoadReport(
            model_id=manifest.model_id,
            model_version=manifest.version,
            architecture_id=architecture_id,
            architecture_revision=architecture_revision,
            checkpoint_sha256=actual_digest,
            checkpoint_bytes=checkpoint_bytes,
            tensor_count=tensor_count,
            parameter_count=parameter_count,
        )
