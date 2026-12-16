"""Fingerprint-safe latent cache primitives; never mixes incompatible VAE spaces."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

from ..encoders.contracts import LatentSpec


@dataclass(frozen=True)
class LatentMetadata:
    asset_id: str
    asset_sha256: str
    caption: str
    source: str
    license_id: str
    rights_verified: bool
    vae_fingerprint: str
    text_encoder_id: str
    text_encoder_revision: str
    context_dim: int

    def validate(self) -> None:
        if not self.asset_id or len(self.asset_sha256) != 64:
            raise ValueError("latent metadata requires asset_id and SHA-256")
        if not self.source or not self.license_id or not self.rights_verified:
            raise PermissionError("latent cache requires verified source, license and rights")
        if not self.vae_fingerprint or not self.text_encoder_id or not self.text_encoder_revision:
            raise ValueError("latent cache requires exact encoder fingerprints")
        if self.context_dim <= 0:
            raise ValueError("context_dim must be positive")


@dataclass(frozen=True)
class LatentSample:
    latents: Any
    text_hidden_states: Any
    attention_mask: Any
    metadata: LatentMetadata


def validate_sample(sample: LatentSample, spec: LatentSpec) -> None:
    sample.metadata.validate()
    if sample.metadata.vae_fingerprint != spec.fingerprint:
        raise ValueError("sample was encoded by a different VAE latent space")
    latent_shape = tuple(sample.latents.shape)
    context_shape = tuple(sample.text_hidden_states.shape)
    mask_shape = tuple(sample.attention_mask.shape)
    if len(latent_shape) != 4 or latent_shape[1] != spec.latent_channels:
        raise ValueError("latents must have shape [batch, latent_channels, height, width]")
    if len(context_shape) != 3 or context_shape[-1] != sample.metadata.context_dim:
        raise ValueError("text hidden states must have shape [batch, tokens, context_dim]")
    if mask_shape != context_shape[:2]:
        raise ValueError("attention mask must match text batch and token dimensions")
    if latent_shape[0] != context_shape[0]:
        raise ValueError("latent and text batch sizes differ")


def save_latent_sample(path: str | Path, sample: LatentSample, spec: LatentSpec) -> None:
    """Save tensors + provenance atomically. Requires optional PyTorch at runtime."""
    validate_sample(sample, spec)
    import torch

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    payload: dict[str, Any] = {
        "latents": sample.latents.detach().cpu(),
        "text_hidden_states": sample.text_hidden_states.detach().cpu(),
        "attention_mask": sample.attention_mask.detach().cpu(),
        "metadata": asdict(sample.metadata),
        "latent_spec": asdict(spec),
        "format_version": 1,
    }
    torch.save(payload, temporary)
    temporary.replace(destination)


def load_latent_sample(path: str | Path, expected_spec: LatentSpec) -> LatentSample:
    """Load only tensor/primitive payloads; validate VAE fingerprint before returning."""
    import torch

    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if payload.get("format_version") != 1:
        raise ValueError("unsupported latent cache format")
    stored_spec = LatentSpec(**payload["latent_spec"])
    expected_spec.assert_compatible(stored_spec)
    metadata = LatentMetadata(**payload["metadata"])
    sample = LatentSample(
        payload["latents"], payload["text_hidden_states"],
        payload["attention_mask"], metadata,
    )
    validate_sample(sample, expected_spec)
    return sample
