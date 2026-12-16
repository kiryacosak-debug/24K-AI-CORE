"""Stable contracts between latent generators and independently licensed encoders.

The contracts deliberately contain no framework imports: the base package remains
lightweight and can inspect manifests without installing PyTorch or Diffusers.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Sequence, runtime_checkable


@dataclass(frozen=True)
class LatentSpec:
    """Identity of one VAE latent space; matching channel count alone is insufficient."""

    family: str
    revision: str
    latent_channels: int
    downsample_factor: int
    scaling_factor: float
    input_channels: int = 3
    input_range: str = "minus_one_to_one"

    def __post_init__(self) -> None:
        if not self.family.strip() or not self.revision.strip():
            raise ValueError("latent family and revision are required")
        if min(self.latent_channels, self.downsample_factor, self.input_channels) <= 0:
            raise ValueError("latent dimensions and downsample factor must be positive")
        if self.scaling_factor <= 0:
            raise ValueError("scaling_factor must be positive")
        if self.input_range not in {"zero_to_one", "minus_one_to_one"}:
            raise ValueError("unsupported image input range")

    @property
    def fingerprint(self) -> str:
        return (
            f"{self.family}:{self.revision}:c{self.latent_channels}:"
            f"d{self.downsample_factor}:s{self.scaling_factor:.12g}:"
            f"rgb-{self.input_range}"
        )

    def assert_compatible(self, other: "LatentSpec") -> None:
        if self != other:
            raise ValueError(
                "incompatible latent spaces: "
                f"expected {self.fingerprint}, received {other.fingerprint}"
            )


@dataclass(frozen=True)
class TextEncoding:
    """Encoder output plus tokenizer mask; mask must be honored by downstream attention."""

    hidden_states: Any
    attention_mask: Any
    encoder_id: str
    revision: str
    context_dim: int
    tokenizer_id: str | None = None
    tokenizer_revision: str | None = None

    def __post_init__(self) -> None:
        if not self.encoder_id.strip() or not self.revision.strip():
            raise ValueError("text encoder identity and revision are required")
        if self.context_dim <= 0:
            raise ValueError("context_dim must be positive")


@runtime_checkable
class LatentAutoencoder(Protocol):
    spec: LatentSpec

    def encode(self, images: Any, *, sample_posterior: bool = False) -> Any: ...
    def decode(self, latents: Any) -> Any: ...


@runtime_checkable
class TextEncoder(Protocol):
    encoder_id: str
    revision: str
    context_dim: int
    tokenizer_id: str
    tokenizer_revision: str

    def encode(self, prompts: Sequence[str], *, max_length: int | None = None) -> TextEncoding: ...
