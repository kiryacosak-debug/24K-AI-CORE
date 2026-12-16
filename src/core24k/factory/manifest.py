"""Component-level model manifests and fail-closed readiness checks."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable
from ..contracts import ComponentLicense, ResourceRequirements, TaskType

@dataclass(frozen=True)
class ModelManifest:
    model_id: str
    version: str
    tasks: tuple[TaskType, ...]
    code: ComponentLicense
    weights: ComponentLicense
    components: tuple[ComponentLicense, ...] = ()
    resources: ResourceRequirements = ResourceRequirements()
    checkpoint_sha256: str = ""

    def readiness(self) -> tuple[bool, tuple[str, ...]]:
        problems: list[str] = []
        if not self.model_id.strip() or not self.version.strip():
            problems.append("model_id and version are required")
        if not self.checkpoint_sha256 or len(self.checkpoint_sha256) != 64:
            problems.append("checkpoint SHA-256 must be recorded")
        for item in (self.code, self.weights, *self.components):
            if not item.reviewed:
                problems.append(f"unreviewed license: {item.name}")
            if not item.commercial_use_approved:
                problems.append(f"commercial use not approved: {item.name}")
            if not item.source_url.strip():
                problems.append(f"missing source URL: {item.name}")
        return not problems, tuple(problems)

def validate_manifest_set(manifests: Iterable[ModelManifest]) -> None:
    seen: set[str] = set()
    for manifest in manifests:
        if manifest.model_id in seen:
            raise ValueError(f"duplicate model id: {manifest.model_id}")
        seen.add(manifest.model_id)
        ready, problems = manifest.readiness()
        if not ready:
            raise PermissionError("; ".join(problems))
