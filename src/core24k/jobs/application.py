"""Application composition for the authenticated native 24K worker.

This is the single assembly point between the cognitive runtime, verified
image/video checkpoints, tenant-private assets and the durable job queue.
Infrastructure clients and credentials remain deployment-owned dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.jobs.engine import GenerationJobRepository
from core24k.jobs.native_bundle import NativeModelBundle
from core24k.jobs.native_runtime import (
    NativeWorkerProcess,
    create_native_worker,
)
from core24k.jobs.native_backend import NativeReferenceConditioner, PrivateAssetStore
from core24k.jobs.private_tensor_assets import PrivateTensorAssetStore
from core24k.storage.private_assets import PrivateAssetService


@dataclass(frozen=True)
class NativeWorkerApplication:
    """Fully composed worker service for native Generate, Edit and Video jobs."""

    process: NativeWorkerProcess
    cognitive_system: Any
    model_bundle: NativeModelBundle

    def run_forever(self) -> None:
        """Run the queue consumer in the foreground for a process supervisor."""
        self.process.run_forever()

    def stop(self) -> None:
        """Request graceful shutdown of the queue consumer."""
        self.process.stop()


def build_native_worker_application(
    *,
    repository: GenerationJobRepository,
    cognitive_system: Any,
    model_bundle: NativeModelBundle,
    assets: PrivateAssetStore,
    context: PrincipalContext,
    worker_id: str,
    idle_poll_seconds: float = 1.0,
    lease_seconds: int = 120,
    reference_conditioner: NativeReferenceConditioner | None = None,
) -> NativeWorkerApplication:
    """Compose the complete native inference worker without remote fallbacks.

    The caller must supply a verified, tenant-authenticated cognitive runtime,
    a bundle whose three model checkpoints passed strict integrity loading, and
    a private asset store. No default/random weights or public asset store are
    created here.
    """
    if not isinstance(context, PrincipalContext):
        raise TypeError("context must be an authenticated PrincipalContext")
    runtime = getattr(cognitive_system, "runtime", None)
    if runtime is None or not isinstance(getattr(runtime, "context", None), PrincipalContext):
        raise TypeError("cognitive_system must expose its authenticated model runtime")
    require_same_tenant(runtime.context.tenant.tenant_id, context)
    status = cognitive_system.status()
    if status.tenant_id != context.tenant.tenant_id:
        raise PermissionError("active cognitive model belongs to another tenant")
    if not isinstance(model_bundle, NativeModelBundle):
        raise TypeError("model_bundle must be a verified NativeModelBundle")

    native_assets = PrivateTensorAssetStore(assets) if isinstance(assets, PrivateAssetService) else assets
    image_backend, video_backend = model_bundle.build_backends(
        cognitive_system=cognitive_system,
        assets=native_assets,
        reference_conditioner=reference_conditioner,
    )
    worker = create_native_worker(
        repository,
        image_backend=image_backend,
        video_backend=video_backend,
        lease_seconds=lease_seconds,
    )
    process = NativeWorkerProcess(
        worker,
        context=context,
        worker_id=worker_id,
        idle_poll_seconds=idle_poll_seconds,
    )
    return NativeWorkerApplication(
        process=process,
        cognitive_system=cognitive_system,
        model_bundle=model_bundle,
    )
