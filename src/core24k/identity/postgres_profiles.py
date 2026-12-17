"""Tenant-scoped durable canonical identity profile storage.

Profiles are append-only versioned snapshots. The reference bank remains the
authority for validating that referenced assets exist and belong to a character.
"""
from __future__ import annotations

import json
from typing import Any, Callable, ContextManager

from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.identity.body_geometry import BodyGeometryProfile
from core24k.identity.profile import CharacterIdentityProfile
from core24k.identity.reference_bank import IdentityReferenceBank

ConnectionFactory = Callable[[], ContextManager[Any]]


class PostgresCharacterIdentityProfileRegistry:
    """PostgreSQL-backed registry implementing the canonical profile get API.

    Tenant scope comes only from a verified PrincipalContext. Database RLS is
    also enforced; this class never accepts a tenant ID from a request payload.
    """

    def __init__(
        self, connection_factory: ConnectionFactory, reference_bank: IdentityReferenceBank
    ) -> None:
        if not callable(connection_factory):
            raise TypeError("connection_factory must be callable")
        self._connection_factory = connection_factory
        self.reference_bank = reference_bank

    @staticmethod
    def _scope(context: PrincipalContext, character_id: str) -> str:
        if not isinstance(context, PrincipalContext):
            raise TypeError("verified PrincipalContext is required")
        require_same_tenant(context.tenant.tenant_id, context)
        if not isinstance(character_id, str) or not character_id.strip():
            raise ValueError("character_id is required")
        return character_id.strip()

    @staticmethod
    def _install_tenant(cursor: Any, context: PrincipalContext) -> None:
        cursor.execute("SELECT set_config('app.tenant_id', %s, true)",
                       (context.tenant.tenant_id,))

    @staticmethod
    def _encode(profile: CharacterIdentityProfile) -> str:
        body = None
        if profile.body_geometry is not None:
            body = {
                "character_id": profile.body_geometry.character_id,
                "version": profile.body_geometry.version,
                "ratios": dict(profile.body_geometry.ratios),
                "source_reference_ids": list(profile.body_geometry.source_reference_ids),
            }
        return json.dumps({
            "canonical_face_reference_id": profile.canonical_face_reference_id,
            "canonical_pose_reference_id": profile.canonical_pose_reference_id,
            "body_geometry": body,
            "attributes": dict(profile.attributes or {}),
        }, sort_keys=True, separators=(",", ":"), allow_nan=False)

    def _decode(self, character_id: str, version: int, payload: Any, reference_bank: Any | None = None) -> CharacterIdentityProfile:
        state = payload if isinstance(payload, dict) else json.loads(payload)
        raw_body = state.get("body_geometry")
        body = BodyGeometryProfile(**raw_body) if raw_body is not None else None
        profile = CharacterIdentityProfile(
            character_id=character_id,
            version=version,
            canonical_face_reference_id=state["canonical_face_reference_id"],
            canonical_pose_reference_id=state.get("canonical_pose_reference_id"),
            body_geometry=body,
            attributes=dict(state.get("attributes") or {}),
        )
        bank = reference_bank or self.reference_bank
        profile.validate(bank)
        for reference_id in (
            profile.canonical_face_reference_id,
            profile.canonical_pose_reference_id,
        ):
            if reference_id is None:
                continue
            reference = bank.get(reference_id)
            if not reference.rights_verified or not reference.rights_provenance.strip():
                raise PermissionError("canonical profile references require explicit rights attestation")
        return profile

    def for_context(self, context: PrincipalContext) -> "TenantBoundIdentityProfileRegistry":
        """Bind reads to a verified tenant context for conditioning adapters."""
        if not isinstance(context, PrincipalContext):
            raise TypeError("verified PrincipalContext is required")
        reference_bank = (
            self.reference_bank.for_context(context)
            if callable(getattr(self.reference_bank, "for_context", None))
            else self.reference_bank
        )
        return TenantBoundIdentityProfileRegistry(self, context, reference_bank)

    def register(
        self, profile: CharacterIdentityProfile, *, context: PrincipalContext
    ) -> None:
        if not isinstance(profile, CharacterIdentityProfile):
            raise TypeError("profile must be a CharacterIdentityProfile")
        character_id = self._scope(context, profile.character_id)
        reference_bank = (
            self.reference_bank.for_context(context)
            if callable(getattr(self.reference_bank, "for_context", None))
            else self.reference_bank
        )
        profile.validate(reference_bank)
        for reference_id in (
            profile.canonical_face_reference_id,
            profile.canonical_pose_reference_id,
        ):
            if reference_id is None:
                continue
            reference = reference_bank.get(reference_id)
            if not reference.rights_verified or not reference.rights_provenance.strip():
                raise PermissionError("canonical profile references require explicit rights attestation")
        payload = self._encode(profile)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute("""
                        INSERT INTO core_character_identity_profiles
                            (tenant_id, character_id, version, profile_json)
                        VALUES (%s, %s, %s, %s::jsonb)
                    """, (context.tenant.tenant_id, character_id, profile.version, payload))

    def get(
        self, character_id: str, version: int | None = None, *,
        context: PrincipalContext,
    ) -> CharacterIdentityProfile:
        character_id = self._scope(context, character_id)
        if version is not None and (type(version) is not int or version < 1):
            raise ValueError("profile version must be a positive integer")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    if version is None:
                        cursor.execute("""
                            SELECT version, profile_json
                            FROM core_character_identity_profiles
                            WHERE tenant_id = %s AND character_id = %s
                            ORDER BY version DESC LIMIT 1
                        """, (context.tenant.tenant_id, character_id))
                    else:
                        cursor.execute("""
                            SELECT version, profile_json
                            FROM core_character_identity_profiles
                            WHERE tenant_id = %s AND character_id = %s AND version = %s
                        """, (context.tenant.tenant_id, character_id, version))
                    row = cursor.fetchone()
        if row is None:
            raise LookupError("canonical identity profile version is unavailable")
        reference_bank = (
            self.reference_bank.for_context(context)
            if callable(getattr(self.reference_bank, "for_context", None))
            else self.reference_bank
        )
        return self._decode(character_id, int(row[0]), row[1], reference_bank)

    def latest_version(
        self, character_id: str, *, context: PrincipalContext
    ) -> int | None:
        character_id = self._scope(context, character_id)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute("""
                        SELECT MAX(version) FROM core_character_identity_profiles
                        WHERE tenant_id = %s AND character_id = %s
                    """, (context.tenant.tenant_id, character_id))
                    row = cursor.fetchone()
        return int(row[0]) if row and row[0] is not None else None


class TenantBoundIdentityProfileRegistry:
    """Context-bound read adapter matching CharacterIdentityProfileRegistry."""

    def __init__(
        self, registry: PostgresCharacterIdentityProfileRegistry,
        context: PrincipalContext, reference_bank: Any,
    ) -> None:
        self._registry = registry
        self._context = context
        self.reference_bank = reference_bank

    def get(
        self, character_id: str, version: int | None = None
    ) -> CharacterIdentityProfile:
        return self._registry.get(
            character_id, version, context=self._context
        )

    def latest_version(self, character_id: str) -> int | None:
        return self._registry.latest_version(
            character_id, context=self._context
        )
