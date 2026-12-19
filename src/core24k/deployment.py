"""Environment-driven deployment entrypoint for 24K AI CORE.

A deployment provider owns secrets, identity verification, database connections,
trained checkpoints and hardware-specific model construction. CORE owns the
validated composition contract and never invents insecure defaults.
"""
from __future__ import annotations

import importlib
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from core24k.application import create_native_core_app
from core24k.auth.session import PrincipalContext
from core24k.jobs.engine import GenerationJobRepository
from core24k.jobs.native_backend import NativeReferenceConditioner
from core24k.jobs.native_bundle import NativeModelBundle
from core24k.profiles.store import ProfileRepository
from core24k.storage.private_assets import PrivateAssetService


@dataclass(frozen=True)
class CoreDeploymentDependencies:
    """Complete, deployment-owned dependencies required to start native CORE."""

    verifier: Any
    expected_issuer: str
    expected_audience: str
    repository: GenerationJobRepository
    profiles: ProfileRepository
    assets: PrivateAssetService
    cognitive_system: Any | None = None
    cognitive_system_factory: Callable[[PrincipalContext], Any] | None = None
    model_bundle: NativeModelBundle | None = None
    worker_context: PrincipalContext | None = None
    worker_id: str | None = None
    reference_conditioner: NativeReferenceConditioner | None = None
    learning_run_store: Any | None = None
    learning_worker_id: str | None = None
    identity_connection_factory: Any | None = None
    require_signed_checkpoint_manifests: bool = False
    gateway_options: Mapping[str, object] = field(default_factory=dict)
    idle_poll_seconds: float = 1.0
    lease_seconds: int = 120


def _load_provider(specification: str) -> Any:
    """Load 'python.module:factory' from deployment-owned code."""
    module_name, separator, attribute = specification.partition(":")
    if not separator or not module_name.strip() or not attribute.strip():
        raise ValueError(
            "CORE_DEPLOYMENT_PROVIDER must use the form 'python.module:factory'"
        )
    module = importlib.import_module(module_name)
    provider = getattr(module, attribute, None)
    if not callable(provider):
        raise TypeError("configured CORE deployment provider is not callable")
    return provider


def load_deployment_dependencies(
    environ: Mapping[str, str] | None = None,
) -> CoreDeploymentDependencies:
    """Resolve deployment dependencies without embedding secrets or defaults."""
    env = os.environ if environ is None else environ
    specification = env.get("CORE_DEPLOYMENT_PROVIDER", "").strip()
    if not specification:
        raise RuntimeError(
            "CORE_DEPLOYMENT_PROVIDER is required; configure a trusted provider "
            "that returns CoreDeploymentDependencies. No demo credentials, "
            "random model weights, or remote fallback are created."
        )
    provider = _load_provider(specification)
    dependencies = provider()
    if not isinstance(dependencies, CoreDeploymentDependencies):
        raise TypeError(
            "deployment provider must return core24k.deployment.CoreDeploymentDependencies"
        )
    return dependencies


def _gateway_options(dependencies: CoreDeploymentDependencies) -> dict[str, object]:
    """Merge typed deployment dependencies into the gateway's optional adapters."""
    options = dict(dependencies.gateway_options)
    if dependencies.identity_connection_factory is not None:
        if "identity_connection_factory" in options:
            raise ValueError("identity_connection_factory must be supplied through CoreDeploymentDependencies")
        options["identity_connection_factory"] = dependencies.identity_connection_factory
    return options


def _attach_deployment_status(app: Any, dependencies: CoreDeploymentDependencies) -> None:
    """Expose non-secret composition facts to health/readiness diagnostics."""
    from core24k.storage.s3_objects import S3PrivateObjectStore
    object_store = getattr(dependencies.assets, "_objects", None)
    app.state.deployment_components = {
        "job_repository_persistent": type(dependencies.repository).__name__.startswith("Postgres"),
        "profile_repository_persistent": type(dependencies.profiles).__name__.startswith("Postgres"),
        "private_asset_service_configured": dependencies.assets is not None,
        "private_object_storage_persistent": isinstance(object_store, S3PrivateObjectStore),
        "identity_database_configured": dependencies.identity_connection_factory is not None,
        "outbox_database_configured": getattr(dependencies.repository, "_outbox_connection_factory", None) is not None,
    }

def create_deployment_app(
    environ: Mapping[str, str] | None = None,
) -> Any:
    """Create the complete gateway + native worker ASGI application."""
    dependencies = load_deployment_dependencies(environ)
    if dependencies.learning_run_store is not None and any(
        not callable(getattr(dependencies.learning_run_store, name, None))
        for name in ("claim", "heartbeat", "finish", "fail", "get", "history")
    ):
        raise TypeError("learning_run_store must implement the durable learning run contract")
    if dependencies.learning_run_store is not None and (
        dependencies.cognitive_system is None and dependencies.cognitive_system_factory is None
    ):
        raise ValueError("learning_run_store requires a configured cognitive_system or tenant factory")
    if dependencies.learning_run_store is not None and (
        not isinstance(dependencies.learning_worker_id, str)
        or not dependencies.learning_worker_id.strip()
    ):
        raise ValueError("learning_worker_id is required when learning_run_store is configured")
    if dependencies.learning_run_store is None and dependencies.learning_worker_id is not None:
        raise ValueError("learning_worker_id requires learning_run_store")
    native_parts = (
        dependencies.cognitive_system is not None,
        dependencies.model_bundle is not None,
        dependencies.worker_context is not None,
        dependencies.worker_id is not None,
    )
    if any(native_parts) and not all(native_parts):
        raise ValueError(
            "native execution requires cognitive_system, verified model_bundle, "
            "worker_context, and worker_id together"
        )
    if dependencies.reference_conditioner is not None and not all(native_parts):
        raise ValueError("a native reference conditioner cannot be configured without the native model bundle")
    if type(dependencies.require_signed_checkpoint_manifests) is not bool:
        raise TypeError("require_signed_checkpoint_manifests must be boolean")
    if dependencies.require_signed_checkpoint_manifests:
        if not all(native_parts):
            raise ValueError("signed checkpoint enforcement requires a complete native model bundle")
        if not all(
            getattr(getattr(dependencies.model_bundle, name, None), "manifest_signature_verified", False)
            for name in ("image", "video", "autoencoder")
        ):
            raise ValueError("all native image/video/autoencoder manifests must verify against the trusted Ed25519 key")
    options = _gateway_options(dependencies)
    if all(native_parts):
        app = create_native_core_app(
            verifier=dependencies.verifier,
            expected_issuer=dependencies.expected_issuer,
            expected_audience=dependencies.expected_audience,
            repository=dependencies.repository,
            profiles=dependencies.profiles,
            assets=dependencies.assets,
            cognitive_system=dependencies.cognitive_system,
            cognitive_system_factory=dependencies.cognitive_system_factory,
            model_bundle=dependencies.model_bundle,
            worker_context=dependencies.worker_context,
            worker_id=dependencies.worker_id,
            reference_conditioner=dependencies.reference_conditioner,
            gateway_options=options,
            idle_poll_seconds=dependencies.idle_poll_seconds,
            lease_seconds=dependencies.lease_seconds,
        )
        app.state.cognitive_learning_run_store = dependencies.learning_run_store
        app.state.cognitive_learning_worker_id = dependencies.learning_worker_id
        _attach_deployment_status(app, dependencies)
        return app

    # The complete gateway/UI can run before native checkpoints are trained.
    # No worker or inference backend is fabricated; unavailable tasks fail closed.
    from core24k.gateway.app import create_app

    reserved = {
        "verifier", "expected_issuer", "expected_audience", "job_repository",
        "profiles", "assets", "cognitive_system", "cognitive_system_factory", "native_worker",
    }
    conflicts = reserved.intersection(options)
    if conflicts:
        raise ValueError(
            "gateway_options cannot override deployment-owned dependencies: "
            + ", ".join(sorted(conflicts))
        )
    app = create_app(
        verifier=dependencies.verifier,
        expected_issuer=dependencies.expected_issuer,
        expected_audience=dependencies.expected_audience,
        job_repository=dependencies.repository,
        profiles=dependencies.profiles,
        assets=dependencies.assets,
        cognitive_system=dependencies.cognitive_system,
        cognitive_system_factory=dependencies.cognitive_system_factory,
        **options,
    )
    app.state.deployment_mode = "control_plane"
    app.state.native_model_bundle = None
    app.state.native_reference_conditioner = None
    app.state.cognitive_learning_run_store = dependencies.learning_run_store
    app.state.cognitive_learning_worker_id = dependencies.learning_worker_id
    _attach_deployment_status(app, dependencies)
    return app
