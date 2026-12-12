"""Tenant-scoped reusable knowledge distilled from repeated causal evidence."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib, json
from threading import RLock
from typing import Any
from .causal_learning import CausalLearningReport, CausalEffectEstimate

def _canon(v: Any) -> Any:
    if isinstance(v, dict): return {str(k): _canon(v[k]) for k in sorted(v)}
    if isinstance(v, (tuple, list)): return [_canon(x) for x in v]
    if v is None or isinstance(v, (str, int, float, bool)): return v
    raise TypeError(f"unsupported knowledge value: {type(v).__name__}")

def _req(v: str, name: str) -> str:
    if not isinstance(v, str) or not v.strip(): raise ValueError(f"{name} must be non-empty")
    return v.strip()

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
        for name in ("knowledge_id","tenant_id","model_id","benchmark_sha256",
                     "protocol_sha256","baseline_sha256","parameter","conclusion"):
            object.__setattr__(self, name, _req(getattr(self,name), name))
        if type(self.samples) is not int or self.samples < 2: raise ValueError("samples must be >= 2")
        if self.conclusion not in {"consistent_benefit_on_measured_metrics","consistent_regression_on_measured_metrics"}:
            raise ValueError("only consistent findings may be integrated")
        if len(self.source_event_ids) < 2 or len(set(self.source_event_ids)) != len(self.source_event_ids):
            raise ValueError("unique provenance event IDs are required")
        if self.status != "evidence_scoped_candidate": raise ValueError("invalid knowledge status")

@dataclass(frozen=True)
class KnowledgeIntegrationReport:
    integrated: tuple[ValidatedKnowledge, ...]
    skipped: int
    reason: str

class KnowledgeIntegrationEngine:
    """Append-only in-process store; entries are evidence-scoped, not universal facts."""
    def __init__(self, *, minimum_samples: int = 3):
        if type(minimum_samples) is not int or minimum_samples < 2: raise ValueError("minimum_samples must be >= 2")
        self.minimum_samples = minimum_samples
        self._lock = RLock()
        self._entries: dict[str, ValidatedKnowledge] = {}

    def integrate(self, report: CausalLearningReport, *, tenant_id: str, model_id: str) -> KnowledgeIntegrationReport:
        if not isinstance(report, CausalLearningReport): raise TypeError("report must be CausalLearningReport")
        tenant_id, model_id = _req(tenant_id,"tenant_id"), _req(model_id,"model_id")
        accepted, skipped = [], 0
        for e in report.estimates:
            if not isinstance(e, CausalEffectEstimate): raise TypeError("invalid causal estimate")
            if e.samples < self.minimum_samples or e.conclusion not in {
                "consistent_benefit_on_measured_metrics","consistent_regression_on_measured_metrics"
            } or len(e.source_event_ids) < self.minimum_samples:
                skipped += 1
                continue
            identity = {
                "tenant":tenant_id,"model":model_id,"benchmark":e.benchmark_sha256,
                "protocol":e.protocol_sha256,"baseline":e.matched_baseline_sha256,
                "parameter":e.parameter,"value":_canon(e.tested_value),
                "events":sorted(e.source_event_ids),"conclusion":e.conclusion,
            }
            key = hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()
            accepted.append(ValidatedKnowledge(
                key,tenant_id,model_id,e.benchmark_sha256,e.protocol_sha256,
                e.matched_baseline_sha256,e.parameter,e.tested_value,e.samples,e.conclusion,
                e.mean_action_accuracy_delta,e.action_accuracy_ci95,e.mean_value_mae_delta,
                e.value_mae_ci95,tuple(sorted(e.source_event_ids)),report.limitations
            ))
        with self._lock:
            for entry in accepted:
                old=self._entries.get(entry.knowledge_id)
                if old is not None and old != entry: raise ValueError("knowledge ID collision")
                self._entries[entry.knowledge_id]=entry
        return KnowledgeIntegrationReport(tuple(accepted),skipped,
            "Repeated findings are reusable only inside their tenant/model/benchmark/protocol/baseline scope.")

    def retrieve(self, *, tenant_id: str, model_id: str, benchmark_sha256: str | None = None,
                 protocol_sha256: str | None = None, parameter: str | None = None) -> tuple[ValidatedKnowledge,...]:
        tenant_id,model_id=_req(tenant_id,"tenant_id"),_req(model_id,"model_id")
        with self._lock: entries=tuple(self._entries.values())
        return tuple(sorted((e for e in entries if e.tenant_id==tenant_id and e.model_id==model_id
            and (benchmark_sha256 is None or e.benchmark_sha256==benchmark_sha256)
            and (protocol_sha256 is None or e.protocol_sha256==protocol_sha256)
            and (parameter is None or e.parameter==parameter)),
            key=lambda e:(e.benchmark_sha256,e.parameter,e.knowledge_id)))
    def __len__(self):
        with self._lock: return len(self._entries)
