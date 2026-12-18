"""Composition root and long-running process for native 24K job execution."""
from __future__ import annotations

import time
from threading import Event
from typing import Any

import torch

from core24k.auth.session import PrincipalContext
from core24k.conditioning.cognitive import CognitiveCoreTextConditioner
from core24k.editing.private_asset_loader import PrivateAssetEditLoader
from core24k.jobs.engine import GenerationJobRepository, JobOperation
from core24k.jobs.native_backend import (
    NativeImageBackend,
    NativeReferenceConditioner,
    NativeVideoBackend,
    PrivateAssetStore,
    TrainedModelProof,
)
from core24k.jobs.worker import GenerationWorker, WorkerOutcome
from core24k.models.flow_dit import FlowDiT
from core24k.models.latent_autoencoder import NativeLatentAutoencoder
from core24k.models.video_flow_dit import VideoFlowDiT


def _context_dimension(model: torch.nn.Module, projection_name: str) -> int:
    projection = getattr(model, projection_name, None)
    dimension = getattr(projection, "in_features", None)
    if type(dimension) is not int or dimension < 1:
        raise TypeError(f"model must expose a valid {projection_name}.in_features")
    return dimension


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
    reference_conditioner: NativeReferenceConditioner | None = None,
    edit_asset_loader: PrivateAssetEditLoader | None = None,
) -> tuple[NativeImageBackend, NativeVideoBackend]:
    """Compose Generate/Edit/Video around one shared, active cognitive brain.

    All model instances must already have been loaded from verified checkpoints.
    No untrained adapter projection or remote model fallback is introduced.
    """
    image_context_dim = _context_dimension(image_model, "context_projection")
    video_context_dim = _context_dimension(video_model, "text_projection")
    if reference_conditioner is not None:
        reference_context_dim = getattr(reference_conditioner, "context_dim", None)
        if reference_context_dim != image_context_dim or reference_context_dim != video_context_dim:
            raise ValueError("native reference conditioner context dimension must match both generators")
    if image_model.latent_channels != video_model.latent_channels:
        raise ValueError("image and video models must share latent channel count")
    if image_model.latent_channels != autoencoder.latent_channels:
        raise ValueError("both generators and autoencoder must share latent channels")
    conditioner = create_shared_text_conditioner(
        cognitive_system,
        image_context_dim=image_context_dim,
        video_context_dim=video_context_dim,
    )
    if edit_asset_loader is None:
        private_service = getattr(assets, "service", None)
        if private_service is not None:
            edit_asset_loader = PrivateAssetEditLoader(
                private_service, input_range="minus_one_to_one",
            )
    image_backend = NativeImageBackend(
        model=image_model,
        autoencoder=autoencoder,
        conditioner=conditioner,
        assets=assets,
        model_proof=image_model_proof,
        autoencoder_proof=autoencoder_proof,
        reference_conditioner=reference_conditioner,
        edit_asset_loader=edit_asset_loader,
        device=device,
    )
    video_backend = NativeVideoBackend(
        model=video_model,
        autoencoder=autoencoder,
        conditioner=conditioner,
        assets=assets,
        model_proof=video_model_proof,
        autoencoder_proof=autoencoder_proof,
        reference_conditioner=reference_conditioner,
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


class NativeWorkerProcess:
    """Long-running authenticated worker loop; safe to stop between job claims."""

    def __init__(
        self,
        worker: GenerationWorker,
        *,
        context: PrincipalContext,
        worker_id: str,
        idle_poll_seconds: float = 1.0,
    ) -> None:
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("worker_id must be non-empty")
        if not isinstance(idle_poll_seconds, (int, float)) or not 0.05 <= idle_poll_seconds <= 60:
            raise ValueError("idle_poll_seconds must be between 0.05 and 60")
        self.worker = worker
        self.context = context
        self.worker_id = worker_id
        self.idle_poll_seconds = float(idle_poll_seconds)
        self._stop = Event()

    def stop(self) -> None:
        """Request graceful shutdown; an active inference finishes or is cancelled."""
        self._stop.set()

    def run_forever(self) -> None:
        """Poll durable jobs until stop() is requested.

        Exceptions are deliberately allowed to reach the process supervisor instead
        of being swallowed and silently turning a broken worker into an idle one.
        """
        while not self._stop.is_set():
            outcome: WorkerOutcome | None = self.worker.run_once(
                self.context,
                self.worker_id,
                now=time.time(),
            )
            if outcome is None:
                self._stop.wait(self.idle_poll_seconds)
