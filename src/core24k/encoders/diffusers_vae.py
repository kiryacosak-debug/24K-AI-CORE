"""Duck-typed adapter for a loaded Diffusers AutoencoderKL instance.

Diffusers and model weights are optional external dependencies. This adapter does not
download weights, select a checkpoint, or imply that its license permits a given use.
"""
from __future__ import annotations

from typing import Any

from .contracts import LatentSpec


class DiffusersAutoencoderAdapter:
    def __init__(
        self,
        model: Any,
        *,
        family: str,
        revision: str,
        scaling_factor: float | None = None,
    ) -> None:
        config = model.config
        channels = int(getattr(config, "latent_channels"))
        configured_scale = scaling_factor
        if configured_scale is None:
            configured_scale = float(getattr(config, "scaling_factor", 1.0))
        block_channels = getattr(config, "block_out_channels", None)
        if not block_channels:
            raise ValueError("VAE config must expose block_out_channels to derive downsample factor")
        downsample = 2 ** (len(block_channels) - 1)
        self.model = model
        self.spec = LatentSpec(
            family=family,
            revision=revision,
            latent_channels=channels,
            downsample_factor=downsample,
            scaling_factor=float(configured_scale),
        )

    def encode(self, images: Any, *, sample_posterior: bool = False) -> Any:
        """Encode RGB tensors; deterministic posterior mode is the cache-safe default."""
        encoded = self.model.encode(images)
        distribution = encoded.latent_dist
        raw = distribution.sample() if sample_posterior else distribution.mode()
        return raw * self.spec.scaling_factor

    def decode(self, latents: Any) -> Any:
        """Decode scaled training latents back to the VAE's configured RGB range."""
        decoded = self.model.decode(latents / self.spec.scaling_factor)
        return decoded.sample if hasattr(decoded, "sample") else decoded[0]

    def eval(self) -> "DiffusersAutoencoderAdapter":
        self.model.eval()
        return self

    def to(self, *args: Any, **kwargs: Any) -> "DiffusersAutoencoderAdapter":
        self.model.to(*args, **kwargs)
        return self
