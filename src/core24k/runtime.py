"""Resource-aware dispatch with a fail-closed license gate."""
from __future__ import annotations

from .contracts import Engine, GenerationRequest, GenerationResult, ResourceProbe
from .auth.session import PrincipalContext
from .policy import LicensePolicy


class RuntimeManager:
    def __init__(self, policy: LicensePolicy, resources: ResourceProbe) -> None:
        self.policy = policy
        self.resources = resources

    def run(
        self, engine: Engine, request: GenerationRequest, *, tenant_id: str | None = None,
        principal_context: PrincipalContext | None = None,
    ) -> GenerationResult:
        request.validate()
        if principal_context is not None:
            if tenant_id != principal_context.tenant.tenant_id:
                raise PermissionError("runtime tenant does not match verified principal context")
        decision = self.policy.evaluate_model(engine.info)
        if not decision.allowed:
            raise PermissionError("engine blocked by governance: " + "; ".join(decision.reasons))

        requirements = engine.info.resources
        if requirements.requires_gpu and self.resources.device_type() == "cpu":
            raise RuntimeError("engine requires a GPU; CPU fallback is not permitted")
        if self.resources.available_vram_mb() < requirements.minimum_vram_mb:
            raise RuntimeError("insufficient available VRAM for selected engine")
        if self.resources.available_ram_mb() < requirements.minimum_ram_mb:
            raise RuntimeError("insufficient available RAM for selected engine")
        if self.resources.device_type() not in requirements.supported_devices:
            raise RuntimeError("current device is not supported by selected engine")
        if principal_context is None:
            return engine.generate(request, tenant_id=tenant_id)
        return engine.generate(request, tenant_id=tenant_id, principal_context=principal_context)
