"""Tenant-scoped PostgreSQL profile repository for persistent character profiles."""
from __future__ import annotations

from typing import Any, Callable, ContextManager

from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.profiles.access import (
    ProfileAccessError, ProfileRecord, ProfileVisibility,
    can_delete_profile, can_read_profile, can_update_profile,
)

ConnectionFactory = Callable[[], ContextManager[Any]]


class PostgresProfileRepository:
    """Persist user profiles under forced tenant RLS; templates stay code-owned."""

    def __init__(
        self, connection_factory: ConnectionFactory, *,
        system_templates: tuple[ProfileRecord, ...] = (),
    ) -> None:
        if not callable(connection_factory):
            raise TypeError("connection_factory must be callable")
        if any(not isinstance(item, ProfileRecord) or not item.is_system_template for item in system_templates):
            raise ValueError("system_templates may contain only trusted system template records")
        self._connection_factory = connection_factory
        self._templates = {item.profile_id: item for item in system_templates}
        if len(self._templates) != len(system_templates):
            raise ValueError("system template profile IDs must be unique")

    @staticmethod
    def _tenant(context: PrincipalContext) -> str:
        if not isinstance(context, PrincipalContext):
            raise TypeError("authenticated PrincipalContext is required")
        require_same_tenant(context.tenant.tenant_id, context)
        return context.tenant.tenant_id

    @staticmethod
    def _install_tenant(cursor: Any, context: PrincipalContext) -> None:
        cursor.execute(
            "SELECT set_config('app.tenant_id', %s, true)",
            (context.tenant.tenant_id,),
        )

    @staticmethod
    def _decode(row: Any) -> ProfileRecord:
        return ProfileRecord(
            profile_id=str(row[0]), owner_id=row[1],
            visibility=ProfileVisibility(str(row[2])),
            is_system_template=bool(row[3]), display_name=str(row[4] or ""),
        )

    def list_for(self, context: PrincipalContext) -> tuple[ProfileRecord, ...]:
        tenant = self._tenant(context)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        """SELECT profile_id, owner_id, visibility, is_system_template, display_name
                           FROM core_character_profiles WHERE tenant_id=%s ORDER BY profile_id""",
                        (tenant,),
                    )
                    rows = cursor.fetchall()
        visible = list(self._templates.values())
        visible.extend(
            profile for profile in (self._decode(row) for row in rows)
            if can_read_profile(profile, context.principal)
        )
        return tuple(sorted(visible, key=lambda item: item.profile_id))

    def get(self, profile_id: str, context: PrincipalContext) -> ProfileRecord:
        tenant = self._tenant(context)
        if not isinstance(profile_id, str) or not profile_id.strip():
            raise ValueError("profile_id must be non-empty")
        template = self._templates.get(profile_id.strip())
        if template is not None:
            if not can_read_profile(template, context.principal):
                raise ProfileAccessError("profile is private or unavailable")
            return template
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        """SELECT profile_id, owner_id, visibility, is_system_template, display_name
                           FROM core_character_profiles
                           WHERE tenant_id=%s AND profile_id=%s""",
                        (tenant, profile_id.strip()),
                    )
                    row = cursor.fetchone()
        if row is None:
            raise KeyError(profile_id)
        profile = self._decode(row)
        if not can_read_profile(profile, context.principal):
            raise ProfileAccessError("profile is private or unavailable")
        return profile

    def create(self, profile: ProfileRecord, context: PrincipalContext) -> ProfileRecord:
        tenant = self._tenant(context)
        if not isinstance(profile, ProfileRecord) or profile.is_system_template:
            raise ProfileAccessError("only trusted system provisioning may create templates")
        if profile.owner_id != context.principal.user_id:
            raise ProfileAccessError("new profile owner must match authenticated account")
        if profile.profile_id in self._templates:
            raise ValueError("profile_id already exists")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        """INSERT INTO core_character_profiles
                           (tenant_id, profile_id, owner_id, visibility, is_system_template, display_name)
                           VALUES (%s, %s, %s, %s, FALSE, %s)""",
                        (tenant, profile.profile_id, profile.owner_id,
                         profile.visibility.value, profile.display_name),
                    )
        return profile

    def update(self, profile: ProfileRecord, context: PrincipalContext) -> ProfileRecord:
        tenant = self._tenant(context)
        if not isinstance(profile, ProfileRecord) or profile.is_system_template:
            raise ProfileAccessError("system templates cannot be updated through profile CRUD")
        current = self.get(profile.profile_id, context)
        if not can_update_profile(current, context.principal):
            raise ProfileAccessError("profile is not writable by this account")
        if profile.owner_id != current.owner_id:
            raise ProfileAccessError("profile ownership cannot be transferred through update")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        """UPDATE core_character_profiles
                           SET visibility=%s, display_name=%s
                           WHERE tenant_id=%s AND profile_id=%s AND owner_id=%s""",
                        (profile.visibility.value, profile.display_name,
                         tenant, profile.profile_id, current.owner_id),
                    )
                    if cursor.rowcount != 1:
                        raise ProfileAccessError("profile changed or is no longer writable")
        return profile

    def delete(self, profile_id: str, context: PrincipalContext) -> None:
        tenant = self._tenant(context)
        current = self.get(profile_id, context)
        if current.is_system_template or not can_delete_profile(current, context.principal):
            raise ProfileAccessError("profile cannot be deleted by this account")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        """DELETE FROM core_character_profiles
                           WHERE tenant_id=%s AND profile_id=%s AND owner_id=%s""",
                        (tenant, current.profile_id, current.owner_id),
                    )
                    if cursor.rowcount != 1:
                        raise ProfileAccessError("profile changed or is no longer writable")
