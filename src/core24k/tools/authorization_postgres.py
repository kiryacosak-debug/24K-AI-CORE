"""Tenant-scoped PostgreSQL tool scopes and one-use invocation approvals."""
from __future__ import annotations

import hashlib
import secrets
from typing import Any, Callable, ContextManager

from core24k.auth.session import PrincipalContext


class PostgresToolScopeProvider:
    def __init__(self, connection_factory: Callable[[], ContextManager[Any]]) -> None:
        self._connection_factory = connection_factory

    def scopes_for(self, context: PrincipalContext) -> frozenset[str]:
        if not isinstance(context, PrincipalContext):
            raise TypeError("authenticated PrincipalContext is required")
        tenant_id = context.tenant.tenant_id
        subject = context.principal.user_id
        with self._connection_factory() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT set_config('app.tenant_id', %s, true)",
                    (tenant_id,),
                )
                cursor.execute(
                    """SELECT scope FROM core_tool_scope_grants
                       WHERE tenant_id=%s AND subject=%s
                         AND revoked_at IS NULL
                         AND (expires_at IS NULL OR expires_at > now())""",
                    (tenant_id, subject),
                )
                rows = cursor.fetchall()
        return frozenset(str(row[0]) for row in rows)


class PostgresToolApprovalVerifier:
    """Issue and atomically consume short-lived approvals bound to one invocation."""

    def __init__(
        self,
        connection_factory: Callable[[], ContextManager[Any]],
        scope_provider: PostgresToolScopeProvider,
    ) -> None:
        self._connection_factory = connection_factory
        self._scope_provider = scope_provider

    @staticmethod
    def _validate_binding(invocation_id: str, tool_name: str) -> None:
        if (
            not isinstance(invocation_id, str) or not invocation_id.strip()
            or len(invocation_id) > 128
            or not isinstance(tool_name, str) or not tool_name.strip()
            or len(tool_name) > 128
        ):
            raise ValueError("approval invocation and tool binding must be bounded")

    def issue(
        self,
        *,
        context: PrincipalContext,
        invocation_id: str,
        tool_name: str,
        expires_in_seconds: int = 120,
    ) -> str:
        if not isinstance(context, PrincipalContext):
            raise TypeError("authenticated PrincipalContext is required")
        self._validate_binding(invocation_id, tool_name)
        if type(expires_in_seconds) is not int or not 15 <= expires_in_seconds <= 300:
            raise ValueError("approval lifetime must be between 15 and 300 seconds")
        scopes = self._scope_provider.scopes_for(context)
        if "tools:approve" not in scopes:
            raise PermissionError("tools:approve scope is required")
        token = secrets.token_urlsafe(32)
        token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        with self._connection_factory() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT set_config('app.tenant_id', %s, true)",
                    (context.tenant.tenant_id,),
                )
                cursor.execute(
                    """INSERT INTO core_tool_approval_tokens
                       (token_sha256, tenant_id, subject, invocation_id, tool_name, expires_at)
                       VALUES (%s, %s, %s, %s, %s, now() + (%s * interval '1 second'))""",
                    (
                        token_hash, context.tenant.tenant_id,
                        context.principal.user_id, invocation_id, tool_name,
                        expires_in_seconds,
                    ),
                )
        return token

    def verify(
        self, *, context: PrincipalContext, invocation: Any, token: str,
    ) -> bool:
        if (
            not isinstance(context, PrincipalContext)
            or not isinstance(token, str) or not token or len(token) > 256
        ):
            return False
        invocation_id = getattr(invocation, "invocation_id", None)
        tool_name = getattr(invocation, "tool_name", None)
        if not isinstance(invocation_id, str) or not isinstance(tool_name, str):
            return False
        token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        with self._connection_factory() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT set_config('app.tenant_id', %s, true)",
                    (context.tenant.tenant_id,),
                )
                cursor.execute(
                    """UPDATE core_tool_approval_tokens
                       SET consumed_at=now()
                       WHERE token_sha256=%s AND tenant_id=%s AND subject=%s
                         AND invocation_id=%s AND tool_name=%s
                         AND consumed_at IS NULL AND expires_at > now()
                       RETURNING token_sha256""",
                    (
                        token_hash, context.tenant.tenant_id,
                        context.principal.user_id, invocation_id, tool_name,
                    ),
                )
                return cursor.fetchone() is not None


def build_postgres_tool_authorizer(
    connection_factory: Callable[[], ContextManager[Any]],
):
    from core24k.tools.runtime import ScopedToolAuthorizer

    scopes = PostgresToolScopeProvider(connection_factory)
    approvals = PostgresToolApprovalVerifier(connection_factory, scopes)
    return ScopedToolAuthorizer(scopes, approvals)
