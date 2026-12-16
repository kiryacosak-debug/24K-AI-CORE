"""Deterministic projection of causal evidence into reusable scoped knowledge.

The causal intervention memory remains the sole source of truth. This module
does not maintain a second cache or persistence layer: it distills a causal
report into immutable, provenance-linked knowledge views on demand.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any

from .causal_learning import CausalLearningReport, CausalEffectEstimate


def _canon(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _canon(value[key]) for key in sorted(value)}
    if isinstance(value, (tuple, list)):
        return [_canon(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"unsupported knowledge value: {type(value).__name__}")


def _req(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty")
    return value.strip()


@dataclass(frozen=True)
class ValidatedKnowledge:
    knowledge_id: str
    tenant_id: str
    model_id: str
    benchmark_sha256: str
    protocol_sha256: str
    baseline_sha256: str
    parameter: str
    tested_value: Any
    samples: int
    conclusion: str
    mean_action_accuracy_delta: float | None
    action_accuracy_ci95: tuple[float, float] | None
    mean_value_mae_delta: float | None
    value_mae_ci95: tuple[float, float] | None
    source_event_ids: tuple[str, ...]
    limitations: tuple[str, ...]
    status: str = "evidence_scoped_candidate"

    def __post_init__(self):
        for name in ("knowledge_id", "tenant_id", "model_id", "benchmark_sha256",
                     "protocol_sha256", "baseline_sha256", "parameter", "conclusion"):
            object.__setattr__(self, name, _req(getattr(self, name), name))
        if type(self.samples) is not int or self.samples < 2:
            raise ValueError("samples must be >= 2")
        if self.conclusion not in {
            "consistent_benefit_on_measured_metrics",
            "consistent_regression_on_measured_metrics",
        }:
            raise ValueError("only consistent findings may be integrated")
        if len(self.source_event_ids) < 2 or len(set(self.source_event_ids)) != len(self.source_event_ids):
            raise ValueError("unique provenance event IDs are required")
        if self.status != "evidence_scoped_candidate":
            raise ValueError("invalid knowledge status")


@dataclass(frozen=True)
class KnowledgeIntegrationReport:
    integrated: tuple[ValidatedKnowledge, ...]
    skipped: int
    reason: str


class KnowledgeIntegrationEngine:
    """Pure evidence distiller; causal memory owns storage and retrieval."""

    def __init__(self, *, minimum_samples: int = 3):
        if type(minimum_samples) is not int or minimum_samples < 2:
            raise ValueError("minimum_samples must be >= 2")
        self.minimum_samples = minimum_samples

    def integrate(
        self, report: CausalLearningReport, *, tenant_id: str, model_id: str,
    ) -> KnowledgeIntegrationReport:
        if not isinstance(report, CausalLearningReport):
            raise TypeError("report must be CausalLearningReport")
        tenant_id, model_id = _req(tenant_id, "tenant_id"), _req(model_id, "model_id")
        accepted: list[ValidatedKnowledge] = []
        skipped = 0
        for estimate in report.estimates:
            if not isinstance(estimate, CausalEffectEstimate):
                raise TypeError("invalid causal estimate")
            if (
                estimate.samples < self.minimum_samples
                or estimate.conclusion not in {
                    "consistent_benefit_on_measured_metrics",
                    "consistent_regression_on_measured_metrics",
                }
                or len(estimate.source_event_ids) < self.minimum_samples
            ):
                skipped += 1
                continue
            identity = {
                "tenant": tenant_id, "model": model_id,
                "benchmark": estimate.benchmark_sha256,
                "protocol": estimate.protocol_sha256,
                "baseline": estimate.matched_baseline_sha256,
                "parameter": estimate.parameter,
                "value": _canon(estimate.tested_value),
                "events": sorted(estimate.source_event_ids),
                "conclusion": estimate.conclusion,
            }
            key = hashlib.sha256(json.dumps(
                identity, sort_keys=True, separators=(",", ":"),
                ensure_ascii=False,
            ).encode("utf-8")).hexdigest()
            accepted.append(ValidatedKnowledge(
                key, tenant_id, model_id, estimate.benchmark_sha256,
                estimate.protocol_sha256, estimate.matched_baseline_sha256,
                estimate.parameter, estimate.tested_value, estimate.samples,
                estimate.conclusion, estimate.mean_action_accuracy_delta,
                estimate.action_accuracy_ci95, estimate.mean_value_mae_delta,
                estimate.value_mae_ci95, tuple(sorted(estimate.source_event_ids)),
                report.limitations,
            ))
        return KnowledgeIntegrationReport(
            tuple(accepted), skipped,
            "Derived on demand from tenant-scoped causal memory; findings remain limited "
            "to their model, benchmark, protocol and baseline.",
        )
