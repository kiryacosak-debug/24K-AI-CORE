"""Tenant-scoped durable identity reference metadata.

Asset bytes remain in the tenant asset store. This repository persists only
immutable reference metadata and never treats an asset URI as authorization.
"""
from __future__ import annotations

import json
from typing import Any, Callable, ContextManager

from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.identity.reference_bank import IdentityReference, ViewAngle

ConnectionFactory = Callable[[], ContextManager[Any]]


class PostgresIdentityReferenceBank:
    def __init__(self, connection_factory: ConnectionFactory) -> None:
        if not callable(connection_factory):
            raise TypeError("connection_factory must be callable")
        self._connection_factory = connection_factory

    @staticmethod
    def _scope(context: PrincipalContext, character_id: str | None = None) -> str:
        if not isinstance(context, PrincipalContext):
            raise TypeError("verified PrincipalContext is required")
        require_same_tenant(context.tenant.tenant_id, context)
        if character_id is not None and (
            not isinstance(character_id, str) or not character_id.strip()
        ):
            raise ValueError("character_id is required")
        return context.tenant.tenant_id

    @staticmethod
    def _install_tenant(cursor: Any, context: PrincipalContext) -> None:
        cursor.execute("SELECT set_config('app.tenant_id', %s, true)",
                       (context.tenant.tenant_id,))

    @staticmethod
    def _decode(row: Any) -> IdentityReference:
        return IdentityReference(
            reference_id=str(row[0]),
            character_id=str(row[1]),
            asset_uri=str(row[2]),
            view_angle=ViewAngle(str(row[3])),
            quality_score=float(row[4]) if row[4] is not None else None,
            canonical_version=int(row[5]),
            rights_verified=bool(row[6]),
            rights_provenance=str(row[7]),
        )

    def for_context(self, context: PrincipalContext) -> "TenantBoundIdentityReferenceBank":
        self._scope(context)
        return TenantBoundIdentityReferenceBank(self, context)

    def add(self, reference: IdentityReference, *, context: PrincipalContext) -> None:
        if not isinstance(reference, IdentityReference):
            raise TypeError("reference must be an IdentityReference")
        tenant = self._scope(context, reference.character_id)
        if not reference.reference_id.strip() or not reference.asset_uri.strip():
            raise ValueError("reference ID and tenant asset URI are required")
        if reference.quality_score is not None and not 0.0 <= reference.quality_score <= 1.0:
            raise ValueError("quality_score must be in [0, 1]")
        if reference.canonical_version < 1:
            raise ValueError("canonical_version must be positive")
        if reference.rights_verified and not reference.rights_provenance.strip():
            raise ValueError("verified references require rights provenance")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute("""
                        INSERT INTO core_identity_references
                            (tenant_id, reference_id, character_id, asset_uri,
                             view_angle, quality_score, canonical_version,
                             rights_verified, rights_provenance)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """, (tenant, reference.reference_id, reference.character_id,
                          reference.asset_uri, reference.view_angle.value,
                          reference.quality_score, reference.canonical_version,
                          reference.rights_verified, reference.rights_provenance))

    def get(
        self, reference_id: str, *, context: PrincipalContext
    ) -> IdentityReference:
        self._scope(context)
        if not isinstance(reference_id, str) or not reference_id.strip():
            raise ValueError("reference_id is required")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute("""
                        SELECT reference_id, character_id, asset_uri, view_angle,
                               quality_score, canonical_version, rights_verified, rights_provenance
                        FROM core_identity_references
                        WHERE tenant_id = %s AND reference_id = %s
                    """, (context.tenant.tenant_id, reference_id))
                    row = cursor.fetchone()
        if row is None:
            raise LookupError("identity reference is unavailable")
        return self._decode(row)

    def all(self, *, context: PrincipalContext) -> tuple[IdentityReference, ...]:
        self._scope(context)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute("""
                        SELECT reference_id, character_id, asset_uri, view_angle,
                               quality_score, canonical_version, rights_verified, rights_provenance
                        FROM core_identity_references
                        WHERE tenant_id = %s ORDER BY character_id, reference_id
                    """, (context.tenant.tenant_id,))
                    rows = cursor.fetchall()
        return tuple(self._decode(row) for row in rows)

    def for_character(
        self, character_id: str, *, context: PrincipalContext
    ) -> tuple[IdentityReference, ...]:
        self._scope(context, character_id)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute("""
                        SELECT reference_id, character_id, asset_uri, view_angle,
                               quality_score, canonical_version, rights_verified, rights_provenance
                        FROM core_identity_references
                        WHERE tenant_id = %s AND character_id = %s
                        ORDER BY reference_id
                    """, (context.tenant.tenant_id, character_id))
                    rows = cursor.fetchall()
        return tuple(self._decode(row) for row in rows)


class TenantBoundIdentityReferenceBank:
    """Reference-bank API bound to a verified tenant for conditioning code."""

    def __init__(
        self, bank: PostgresIdentityReferenceBank, context: PrincipalContext
    ) -> None:
        self._bank = bank
        self._context = context

    def add(self, reference: IdentityReference) -> None:
        self._bank.add(reference, context=self._context)

    def get(self, reference_id: str) -> IdentityReference:
        return self._bank.get(reference_id, context=self._context)

    def all(self) -> tuple[IdentityReference, ...]:
        return self._bank.all(context=self._context)

    def for_character(self, character_id: str) -> tuple[IdentityReference, ...]:
        return self._bank.for_character(character_id, context=self._context)

    def accept_generated_reference(self, *_: object) -> None:
        raise PermissionError(
            "generated outputs cannot update canonical identity automatically; "
            "require human approval and a new canonical version"
        )
