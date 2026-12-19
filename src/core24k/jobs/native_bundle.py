"""Single-configuration loader for the native 24K image/video model bundle.

The loader never creates random-weight inference backends: each component must
pass the existing manifest, SHA-256, architecture and strict state-dict gate.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch

from core24k.jobs.checkpoints import LoadedNativeCheckpoint, load_verified_checkpoint
from core24k.jobs.native_backend import NativeReferenceConditioner, PrivateAssetStore
from core24k.models.flow_dit import FlowDiT
from core24k.models.latent_autoencoder import NativeLatentAutoencoder
from core24k.models.video_flow_dit import VideoFlowDiT


@dataclass(frozen=True)
class NativeModelBundle:
    """Three mutually compatible, verified native generation components."""

    image: LoadedNativeCheckpoint
    video: LoadedNativeCheckpoint
    autoencoder: LoadedNativeCheckpoint
    device: torch.device

    def build_backends(
        self, *, cognitive_system: Any, assets: PrivateAssetStore,
        reference_conditioner: NativeReferenceConditioner | None = None,
    ) -> tuple[Any, Any]:
        """Attach both generators to the same live cognitive model and asset store."""
        from core24k.jobs.native_runtime import create_native_backends

        return create_native_backends(
            cognitive_system=cognitive_system,
            image_model=self.image.model,  # type: ignore[arg-type]
            video_model=self.video.model,  # type: ignore[arg-type]
            autoencoder=self.autoencoder.model,  # type: ignore[arg-type]
            assets=assets,
            image_model_proof=self.image.proof,
            video_model_proof=self.video.proof,
            autoencoder_proof=self.autoencoder.proof,
            device=self.device,
            reference_conditioner=reference_conditioner,
        )


def _config_section(config: Mapping[str, Any], name: str) -> dict[str, Any]:
    value = config.get(name)
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"native bundle config requires an object named '{name}'")
    return dict(value)


def _load_component(
    *,
    model: torch.nn.Module,
    config: dict[str, Any],
    checkpoint_path: str | Path,
    manifest_path: str | Path,
    device: torch.device,
    manifest_public_key: bytes | None,
) -> LoadedNativeCheckpoint:
    loaded = load_verified_checkpoint(
        checkpoint_path,
        manifest_path,
        model=model,
        architecture_id=str(model.architecture_id),
        architecture_revision=str(model.architecture_revision),
        device=device,
        manifest_public_key=manifest_public_key,
    )
    if loaded.config != config:
        raise ValueError(
            f"checkpoint manifest config does not match the constructed "
            f"{model.architecture_id} configuration"
        )
    return loaded


def load_native_model_bundle(
    *,
    config: Mapping[str, Any],
    image_checkpoint: str | Path,
    image_manifest: str | Path,
    video_checkpoint: str | Path,
    video_manifest: str | Path,
    autoencoder_checkpoint: str | Path,
    autoencoder_manifest: str | Path,
    device: torch.device | str = "cpu",
    manifest_public_key: bytes | None = None,
) -> NativeModelBundle:
    """Load image, video and VAE weights from one explicit, compatible config.

    Each manifest's config must exactly equal its corresponding section in
    the supplied bundle config. This prevents a valid checkpoint from being
    silently paired with a differently-shaped model.
    """
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping")
    selected_device = torch.device(device)
    image_config = _config_section(config, "image")
    video_config = _config_section(config, "video")
    autoencoder_config = _config_section(config, "autoencoder")

    image_model = FlowDiT(**image_config)
    video_model = VideoFlowDiT(**video_config)
    autoencoder = NativeLatentAutoencoder(**autoencoder_config)

    image = _load_component(
        model=image_model, config=image_config,
        checkpoint_path=image_checkpoint, manifest_path=image_manifest,
        device=selected_device, manifest_public_key=manifest_public_key,
    )
    video = _load_component(
        model=video_model, config=video_config,
        checkpoint_path=video_checkpoint, manifest_path=video_manifest,
        device=selected_device, manifest_public_key=manifest_public_key,
    )
    vae = _load_component(
        model=autoencoder, config=autoencoder_config,
        checkpoint_path=autoencoder_checkpoint, manifest_path=autoencoder_manifest,
        device=selected_device, manifest_public_key=manifest_public_key,
    )

    if image_model.latent_channels != video_model.latent_channels:
        raise ValueError("image and video checkpoints use different latent channel counts")
    if image_model.latent_channels != autoencoder.latent_channels:
        raise ValueError("generator checkpoints are incompatible with the autoencoder")
    image_context = image_model.context_projection.in_features
    video_context = video_model.text_projection.in_features
    if image_context != video_context:
        raise ValueError("image and video checkpoints require different cognitive widths")

    return NativeModelBundle(
        image=image, video=video, autoencoder=vae, device=selected_device
    )
