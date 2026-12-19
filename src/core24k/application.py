"""Single-tenant native application composition root for 24K AI CORE.

This module connects the authenticated gateway and native Generate/Edit/Video
worker to the *same* durable job repository and private asset service. It does
not create model weights, credentials, or remote fallbacks. Model checkpoints
must already have passed NativeModelBundle verification.
"""
from __future__ import annotations

from typing import Any, Mapping

from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.gateway.app import create_app
from core24k.jobs.application import (
    NativeWorkerApplication,
    build_native_worker_application,
)
from core24k.jobs.engine import GenerationJobRepository
from core24k.jobs.native_bundle import NativeModelBundle
from core24k.jobs.native_backend import NativeReferenceConditioner
from core24k.profiles.store import ProfileRepository
from core24k.storage.private_assets import PrivateAssetService


_RESERVED_GATEWAY_OPTIONS = {
    "verifier",
    "job_repository",
    "jobs",
    "profiles",
    "assets",
    "expected_issuer",
    "expected_audience",
    "native_worker",
    "cognitive_system",
    "cognitive_system_factory",
}


def create_native_core_app(
    *,
    verifier: Any,
    expected_issuer: str,
    expected_audience: str,
    repository: GenerationJobRepository,
    profiles: ProfileRepository,
    assets: PrivateAssetService,
    cognitive_system: Any,
    cognitive_system_factory: Any | None = None,
    model_bundle: NativeModelBundle,
    worker_context: PrincipalContext,
    worker_id: str,
    gateway_options: Mapping[str, object] | None = None,
    idle_poll_seconds: float = 1.0,
    lease_seconds: int = 120,
    reference_conditioner: NativeReferenceConditioner | None = None,
) -> Any:
    """Compose the gateway and native worker around one shared application state.

    The worker context is deliberately explicit and tenant-bound. This factory
    is therefore a single-tenant worker composition; multi-tenant deployments
    should run one isolated worker process per tenant or use the authenticated
    remote-worker transport rather than sharing a privileged context.
    """
    if not expected_issuer.strip() or not expected_audience.strip():
        raise ValueError("issuer and audience are required")
    if not isinstance(worker_context, PrincipalContext):
        raise TypeError("worker_context must be an authenticated PrincipalContext")
    if not isinstance(model_bundle, NativeModelBundle):
        raise TypeError("model_bundle must contain verified native checkpoints")
    runtime = getattr(cognitive_system, "runtime", None)
    runtime_context = getattr(runtime, "context", None)
    if not isinstance(runtime_context, PrincipalContext):
        raise TypeError("cognitive_system must expose an authenticated model runtime")
    require_same_tenant(worker_context.tenant.tenant_id, runtime_context)
    if worker_context.tenant.tenant_id != runtime_context.tenant.tenant_id:
        raise PermissionError("worker and cognitive runtime tenant mismatch")

    worker_app: NativeWorkerApplication = build_native_worker_application(
        repository=repository,
        cognitive_system=cognitive_system,
        model_bundle=model_bundle,
        assets=assets,
        context=worker_context,
        worker_id=worker_id,
        idle_poll_seconds=idle_poll_seconds,
        lease_seconds=lease_seconds,
        reference_conditioner=reference_conditioner,
    )

    options = dict(gateway_options or {})
    conflicts = _RESERVED_GATEWAY_OPTIONS.intersection(options)
    if conflicts:
        raise ValueError(
            "gateway_options cannot override composition-owned dependencies: "
            + ", ".join(sorted(conflicts))
        )

    app = create_app(
        verifier=verifier,
        expected_issuer=expected_issuer,
        expected_audience=expected_audience,
        job_repository=repository,
        profiles=profiles,
        assets=assets,
        native_worker=worker_app.process,
        cognitive_system=cognitive_system,
        cognitive_system_factory=cognitive_system_factory,
        **options,
    )
    # Keep the complete composition reachable for deployment lifecycle/status
    # reporting without creating a second worker or repository.
    app.state.native_worker_application = worker_app
    app.state.generation_repository = repository
    app.state.private_asset_service = assets
    app.state.native_model_bundle = model_bundle
    app.state.native_reference_conditioner = reference_conditioner
    return app
