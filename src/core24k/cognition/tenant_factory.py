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
            return {
                "cognitive_runtime_factory_configured": True,
                "tenant_runtime_cache_populated": bool(self._systems),
                "cognitive_checkpoint_loaded": checkpoint_ready,
            }

    def clear(self) -> None:
        """Drop cached tenant systems when a deployment rotates model/runtime state."""
        with self._lock:
            self._systems.clear()
