"""Fail-closed component governance. Unknown licenses are never auto-approved."""
from __future__ import annotations

from dataclasses import dataclass
from .contracts import ComponentLicense, ModelInfo


@dataclass(frozen=True)
class PolicyDecision:
    allowed: bool
    reasons: tuple[str, ...]


class LicensePolicy:
    def evaluate_component(self, component: ComponentLicense) -> PolicyDecision:
        reasons: list[str] = []
        if not component.reviewed:
            reasons.append(f"{component.name}: license has not been reviewed")
        if not component.license_id.strip() or component.license_id.lower() in {
            "unknown", "proprietary-unknown", "tbd"
        }:
            reasons.append(f"{component.name}: license is unknown")
        if not component.source_url.strip():
            reasons.append(f"{component.name}: source/provenance URL is missing")
        if not component.commercial_use_approved:
            reasons.append(f"{component.name}: commercial use is not approved")
        return PolicyDecision(not reasons, tuple(reasons))

    def evaluate_model(self, model: ModelInfo) -> PolicyDecision:
        components = (model.code_license, model.weights_license, *model.dependencies)
        reasons: list[str] = []
        for component in components:
            reasons.extend(self.evaluate_component(component).reasons)
        if not model.enabled:
            reasons.append(f"{model.model_id}: model is disabled in configuration")
        return PolicyDecision(not reasons, tuple(reasons))
