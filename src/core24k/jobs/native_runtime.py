"""Composition root for native 24K image/video job execution."""
from __future__ import annotations

from typing import Any

import torch

from core24k.conditioning.cognitive import CognitiveCoreTextConditioner
from core24k.jobs.engine import GenerationJobRepository, JobOperation
from core24k.jobs.native_backend import (
    NativeImageBackend,
    NativeVideoBackend,
    PrivateAssetStore,
    TrainedModelProof,
)
from core24k.jobs.worker import GenerationWorker
from core24k.models.flow_dit import FlowDiT
from core24k.models.latent_autoencoder import NativeLatentAutoencoder
from core24k.models.video_flow_dit import VideoFlowDiT


def create_shared_text_conditioner(
    cognitive_system: Any,
    *,
    image_context_dim: int,
    video_context_dim: int,
) -> CognitiveCoreTextConditioner:
    """Bind both generators to the exact active cognitive model and tokenizer."""
    if image_context_dim != video_context_dim:
        raise ValueError("image and video backbones must share one context dimension")
    serving = getattr(cognitive_system, "serving", None)
    tokenizer = getattr(cognitive_system, "tokenizer", None)
    snapshot_method = getattr(serving, "snapshot", None)
    if not callable(snapshot_method):
        raise TypeError("cognitive_system must expose its active serving snapshot")
    snapshot = snapshot_method()
    model = getattr(snapshot, "model", None)
    return CognitiveCoreTextConditioner(
        model=model,
        tokenizer=tokenizer,
        context_dim=image_context_dim,
    )


def create_native_backends(
    *,
    cognitive_system: Any,
    image_model: FlowDiT,
    video_model: VideoFlowDiT,
    autoencoder: NativeLatentAutoencoder,
    assets: PrivateAssetStore,
    image_model_proof: TrainedModelProof,
    video_model_proof: TrainedModelProof,
    autoencoder_proof: TrainedModelProof,
    device: torch.device,
) -> tuple[NativeImageBackend, NativeVideoBackend]:
    """Compose Generate/Edit/Video around one shared, active cognitive brain.

    All model instances must already have been loaded from verified checkpoints.
    No untrained adapter projection or remote model fallback is introduced.
    """
    if image_model.context_dim != video_model.context_dim:
        raise ValueError("image and video model context dimensions must match")
    conditioner = create_shared_text_conditioner(
        cognitive_system,
        image_context_dim=image_model.context_dim,
        video_context_dim=video_model.context_dim,
    )
    image_backend = NativeImageBackend(
        model=image_model,
        autoencoder=autoencoder,
        conditioner=conditioner,
        assets=assets,
        model_proof=image_model_proof,
        autoencoder_proof=autoencoder_proof,
        device=device,
    )
    video_backend = NativeVideoBackend(
        model=video_model,
        autoencoder=autoencoder,
        conditioner=conditioner,
        assets=assets,
        model_proof=video_model_proof,
        autoencoder_proof=autoencoder_proof,
        device=device,
    )
    return image_backend, video_backend


def create_native_worker(
    repository: GenerationJobRepository,
    *,
    image_backend: NativeImageBackend,
    video_backend: NativeVideoBackend,
    lease_seconds: int = 120,
) -> GenerationWorker:
    """Bind Generate + Edit to the native image engine and Video to native video."""
    return GenerationWorker(
        repository,
        {
            JobOperation.GENERATE: image_backend,
            JobOperation.EDIT: image_backend,
            JobOperation.VIDEO: video_backend,
        },
        lease_seconds=lease_seconds,
    )
