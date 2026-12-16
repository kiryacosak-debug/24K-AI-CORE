"""Model-agnostic encoder contracts and optional runtime adapters."""
from .contracts import LatentSpec, TextEncoding, TextEncoder, LatentAutoencoder

__all__ = ["LatentSpec", "TextEncoding", "TextEncoder", "LatentAutoencoder"]
