"""Strict compatibility contracts for a loaded Flow-DiT image stack."""
from __future__ import annotations
from dataclasses import dataclass
import re
from ..encoders.contracts import LatentSpec

@dataclass(frozen=True)
class PipelineCompatibilitySpec:
    model_id: str
    model_version: str
    checkpoint_sha256: str
    architecture_id: str
    architecture_revision: str
    latent_spec: LatentSpec
    text_encoder_id: str
    text_encoder_revision: str
    tokenizer_id: str
    tokenizer_revision: str
    context_dim: int
    width: int
    depth: int
    heads: int
    patch_size: int

    def __post_init__(self) -> None:
        required = (
            self.model_id, self.model_version, self.architecture_id,
            self.architecture_revision, self.text_encoder_id,
            self.text_encoder_revision, self.tokenizer_id, self.tokenizer_revision,
        )
        if any(not value.strip() for value in required):
            raise ValueError("all component identities and revisions are required")
        if not re.fullmatch(r"[a-fA-F0-9]{64}", self.checkpoint_sha256):
            raise ValueError("checkpoint_sha256 must be a 64-character hexadecimal digest")
        if min(self.context_dim, self.width, self.depth, self.heads, self.patch_size) <= 0:
            raise ValueError("model dimensions must be positive")
        if self.width % self.heads:
            raise ValueError("model width must be divisible by attention heads")


def validate_image_stack(model: object, autoencoder: object, text_encoder: object,
                         expected: PipelineCompatibilitySpec) -> None:
    """Fail closed on identity, revision, checkpoint, latent-space or config mismatch."""
    errors: list[str] = []
    actual_arch = getattr(model, "architecture_id", None)
    actual_arch_revision = getattr(model, "architecture_revision", None)
    if actual_arch != expected.architecture_id:
        errors.append("model architecture identity mismatch")
    if actual_arch_revision != expected.architecture_revision:
        errors.append("model architecture revision mismatch")
    if getattr(model, "checkpoint_sha256", None) != expected.checkpoint_sha256:
        errors.append("loaded model checkpoint checksum mismatch")
    if getattr(model, "checkpoint_model_id", None) != expected.model_id:
        errors.append("loaded model checkpoint identity mismatch")
    if getattr(model, "checkpoint_model_version", None) != expected.model_version:
        errors.append("loaded model checkpoint version mismatch")
    actual_latents = getattr(autoencoder, "spec", None)
    if actual_latents != expected.latent_spec:
        actual = getattr(actual_latents, "fingerprint", "missing")
        errors.append(f"VAE latent-space identity mismatch: {actual}")
    if getattr(text_encoder, "encoder_id", None) != expected.text_encoder_id:
        errors.append("text encoder identity mismatch")
    if getattr(text_encoder, "revision", None) != expected.text_encoder_revision:
        errors.append("text encoder revision mismatch")
    if getattr(text_encoder, "tokenizer_id", None) != expected.tokenizer_id:
        errors.append("tokenizer identity mismatch")
    if getattr(text_encoder, "tokenizer_revision", None) != expected.tokenizer_revision:
        errors.append("tokenizer revision mismatch")
    actual_context = getattr(text_encoder, "context_dim", None)
    if actual_context != expected.context_dim:
        errors.append("text encoder context dimension mismatch")
    if getattr(model, "latent_channels", None) != expected.latent_spec.latent_channels:
        errors.append("Flow-DiT latent channel configuration mismatch")
    if getattr(model, "context_projection", None) is None or (
        model.context_projection.in_features != expected.context_dim
    ):
        errors.append("Flow-DiT text context projection mismatch")
    if getattr(model, "width", None) != expected.width:
        errors.append("Flow-DiT width mismatch")
    if len(getattr(model, "blocks", ())) != expected.depth:
        errors.append("Flow-DiT depth mismatch")
    blocks = getattr(model, "blocks", ())
    if not blocks or getattr(blocks[0].self_attention, "num_heads", None) != expected.heads:
        errors.append("Flow-DiT attention head configuration mismatch")
    if getattr(model, "patch_size", None) != expected.patch_size:
        errors.append("Flow-DiT patch size mismatch")
    if errors:
        raise ValueError("incompatible image model stack: " + "; ".join(errors))
