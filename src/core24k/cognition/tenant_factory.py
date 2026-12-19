"""Bounded per-tenant cognitive system factory.

The model/runtime and every durable cognitive store are composed with the
verified tenant context. A cached instance is never reused across tenant IDs.
"""
from __future__ import annotations

from collections import OrderedDict
from threading import RLock
from typing import Callable

from core24k.auth.session import PrincipalContext


class TenantCognitiveSystemFactory:
    """Lazily build and cache one NativeCognitiveSystem per authenticated tenant."""

    def __init__(
        self,
        builder: Callable[[PrincipalContext], object],
        *,
        max_cached_tenants: int = 64,
    ) -> None:
        if not callable(builder):
            raise TypeError("tenant cognitive builder must be callable")
        if type(max_cached_tenants) is not int or not 1 <= max_cached_tenants <= 1024:
            raise ValueError("max_cached_tenants must be between 1 and 1024")
        self._builder = builder
        self._max_cached_tenants = max_cached_tenants
        self._systems: OrderedDict[str, object] = OrderedDict()
        self._lock = RLock()

    def __call__(self, context: PrincipalContext) -> object:
        if not isinstance(context, PrincipalContext):
            raise TypeError("authenticated PrincipalContext is required")
        tenant_id = context.tenant.tenant_id
        with self._lock:
            system = self._systems.get(tenant_id)
            if system is None:
                system = self._builder(context)
                runtime = getattr(system, "runtime", None)
                runtime_context = getattr(runtime, "context", None)
                runtime_tenant = getattr(
                    getattr(runtime_context, "tenant", None), "tenant_id", None,
                )
                authorize = getattr(system, "_authorize", None)
                if runtime_tenant != tenant_id or not callable(authorize):
                    raise PermissionError(
                        "cognitive builder returned a runtime for a different tenant or without authorization"
                    )
                model_id = getattr(system, "model_id", None)
                if not isinstance(model_id, str) or not model_id.strip():
                    raise ValueError("tenant cognitive system has no stable model identity")
                authorize(context)
                self._systems[tenant_id] = system
                while len(self._systems) > self._max_cached_tenants:
                    self._systems.popitem(last=False)
            else:
                self._systems.move_to_end(tenant_id)
                authorize = getattr(system, "_authorize", None)
                if not callable(authorize):
                    raise PermissionError("cached cognitive system lost its authorization boundary")
                authorize(context)
            return system

    def peek(self) -> object | None:
        """Return one cached system for non-user-facing readiness inspection only."""
        with self._lock:
            return next(iter(self._systems.values()), None)

    def readiness_snapshot(self) -> dict[str, object]:
        with self._lock:
            checkpoint_ready = False
            for system in self._systems.values():
                runtime = getattr(system, "runtime", None)
                model_id = getattr(system, "model_id", None)
                resolve_active = getattr(runtime, "resolve_active", None)
                if callable(resolve_active) and isinstance(model_id, str):
                    try:
                        resolve_active(model_id)
                        checkpoint_ready = True
                        break
                    except Exception:
                        continue
            system = next(iter(self._systems.values()), None)
            cycle = getattr(system, "cycle", None)
            memory = getattr(cycle, "memory", None)
            feedback = getattr(system, "feedback_store", None)
            tool_executor = getattr(system, "tool_executor", None)
            return {
                "cognitive_runtime_factory_configured": True,
                "tenant_runtime_cache_populated": bool(self._systems),
                "cognitive_checkpoint_loaded": checkpoint_ready,
                "conversation_memory_persistent": getattr(system, "conversation_store", None) is not None,
                "associative_memory_persistent": getattr(cycle, "associative_memory", None) is not None,
                "semantic_memory_persistent": getattr(system, "semantic_store", None) is not None,
                "dense_memory_retrieval_configured": getattr(memory, "dense_retriever", None) is not None,
                "memory_reranker_configured": getattr(memory, "reranker", None) is not None,
                "verified_episodic_memory_persistent": getattr(memory, "episodic_store", None) is not None,
                "provenance_source_store_persistent": getattr(system, "provenance_store", None) is not None,
                "feedback_store_configured": feedback is not None,
                "observation_reconciliation_configured": all(
                    callable(getattr(feedback, name, None))
                    for name in ("claim_observations", "complete_observation", "retry_observation")
                ),
                "forecast_calibration_configured": callable(
                    getattr(getattr(cycle, "forecast_calibrator", None), "apply_verified_observation", None)
                ),
                "learning_cycle_trigger_configured": callable(
                    getattr(system, "run_learning_cycle", None)
                ),
                "controlled_learning_available": callable(
                    getattr(cycle, "learn_from_corpus", None)
                ),
                "experience_store_configured": getattr(system, "experience_store", None) is not None,
                "safe_tool_executor_configured": tool_executor is not None,
                "safe_tool_audit_configured": getattr(tool_executor, "audit_sink", None) is not None,
            }

    def clear(self) -> None:
        """Drop cached tenant systems when a deployment rotates model/runtime state."""
        with self._lock:
            self._systems.clear()
