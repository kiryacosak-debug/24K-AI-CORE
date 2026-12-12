"""Tenant-scoped profile repository contract and safe in-memory reference adapter.

Production adapters must enforce the same predicates in database queries and
prefer database row-level security. This in-memory adapter is for tests and
local development only; it is not persistent storage.
"""
from __future__ import annotations

from threading import RLock
from typing import Protocol

from core24k.auth.session import AuthenticationError, PrincipalContext, require_same_tenant
from core24k.profiles.access import (
    ProfileAccessError,
    ProfileRecord,
    ProfileVisibility,
    can_delete_profile,
    can_read_profile,
    can_update_profile,
)


class ProfileRepository(Protocol):
    def list_for(self, context: PrincipalContext) -> tuple[ProfileRecord, ...]: ...
    def get(self, profile_id: str, context: PrincipalContext) -> ProfileRecord: ...
    def create(self, profile: ProfileRecord, context: PrincipalContext) -> ProfileRecord: ...
    def update(self, profile: ProfileRecord, context: PrincipalContext) -> ProfileRecord: ...
    def delete(self, profile_id: str, context: PrincipalContext) -> None: ...


def _require_tenant(resource_tenant_id: str, context: PrincipalContext) -> None:
    try:
        require_same_tenant(resource_tenant_id, context)
    except AuthenticationError as exc:
        raise ProfileAccessError("profile is private or unavailable") from exc


class InMemoryProfileRepository:
    """Reference implementation for unit tests; do not use as production DB."""

    def __init__(self, system_templates: tuple[ProfileRecord, ...] = ()) -> None:
        if any(not item.is_system_template for item in system_templates):
            raise ValueError("system_templates may contain only system template records")
        self._templates = {item.profile_id: item for item in system_templates}
        self._records: dict[str, tuple[str, ProfileRecord]] = {}
        self._lock = RLock()

    def list_for(self, context: PrincipalContext) -> tuple[ProfileRecord, ...]:
        with self._lock:
            visible = list(self._templates.values())
            for tenant_id, profile in self._records.values():
                if tenant_id == context.tenant.tenant_id and can_read_profile(profile, context.principal):
                    visible.append(profile)
                elif profile.visibility is ProfileVisibility.PUBLIC and can_read_profile(profile, context.principal):
                    visible.append(profile)
            return tuple(sorted(visible, key=lambda item: item.profile_id))

    def get(self, profile_id: str, context: PrincipalContext) -> ProfileRecord:
        with self._lock:
            profile = self._templates.get(profile_id)
            if profile is None:
                stored = self._records.get(profile_id)
                if stored is None:
                    raise KeyError(profile_id)
                tenant_id, profile = stored
                _require_tenant(tenant_id, context) if profile.visibility is ProfileVisibility.PRIVATE else None
            if not can_read_profile(profile, context.principal):
                raise ProfileAccessError("profile is private or unavailable")
            return profile

    def create(self, profile: ProfileRecord, context: PrincipalContext) -> ProfileRecord:
        if profile.is_system_template:
            raise ProfileAccessError("only trusted system provisioning may create templates")
        if profile.owner_id != context.principal.user_id:
            raise ProfileAccessError("new profile owner must match authenticated account")
        with self._lock:
            if profile.profile_id in self._templates or profile.profile_id in self._records:
                raise ValueError("profile_id already exists")
            self._records[profile.profile_id] = (context.tenant.tenant_id, profile)
            return profile

    def update(self, profile: ProfileRecord, context: PrincipalContext) -> ProfileRecord:
        with self._lock:
            stored = self._records.get(profile.profile_id)
            if stored is None:
                raise KeyError(profile.profile_id)
            tenant_id, current = stored
            _require_tenant(tenant_id, context)
            if not can_update_profile(current, context.principal):
                raise ProfileAccessError("profile is not writable by this account")
            if profile.owner_id != current.owner_id:
                raise ProfileAccessError("profile ownership cannot be transferred through update")
            self._records[profile.profile_id] = (tenant_id, profile)
            return profile

    def delete(self, profile_id: str, context: PrincipalContext) -> None:
        with self._lock:
            stored = self._records.get(profile_id)
            if stored is None:
                if profile_id in self._templates:
                    raise ProfileAccessError("system templates cannot be deleted")
                raise KeyError(profile_id)
            tenant_id, profile = stored
            require_same_tenant(tenant_id, context)
            if not can_delete_profile(profile, context.principal):
                raise ProfileAccessError("profile cannot be deleted by this account")
            del self._records[profile_id]
