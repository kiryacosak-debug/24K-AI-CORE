"""Single entry point joining manifest governance, planning, and generation."""
from __future__ import annotations
from dataclasses import dataclass
from .contracts import Engine, GenerationRequest, GenerationResult, ResourceProbe
from .factory.manifest import ModelManifest
from .inference.planner import InferencePlanner
from .policy import LicensePolicy
from .runtime import RuntimeManager

@dataclass
class CoreOrchestrator:
    policy: LicensePolicy
    resources: ResourceProbe
    planner: InferencePlanner

    def execute(self, engine: Engine, manifest: ModelManifest,
                request: GenerationRequest) -> GenerationResult:
        ready, problems = manifest.readiness()
        if not ready:
            raise PermissionError("manifest blocked: " + "; ".join(problems))
        if engine.info.model_id != manifest.model_id:
            raise ValueError("engine and manifest model IDs do not match")
        self.planner.plan(manifest.resources, self.resources)
        return RuntimeManager(self.policy, self.resources).run(engine, request)
