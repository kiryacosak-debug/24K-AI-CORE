"""Tenant-scoped PostgreSQL tool scopes and one-use invocation approvals."""
from __future__ import annotations

import hashlib
import json
import secrets
from typing import Any, Callable, ContextManager, Mapping
from uuid import uuid4

from core24k.auth.session import PrincipalContext


class PostgresToolScopeProvider:
    def __init__(self, connection_factory: Callable[[], ContextManager[Any]]) -> None:
        self._connection_factory = connection_factory

    def grant_scope(
        self, *, context: PrincipalContext, subject: str,
        scope: str, expires_at: Any | None = None,
    ) -> str:
        if not isinstance(context, PrincipalContext) or not context.principal.is_admin:
            raise PermissionError("administrator identity is required to grant tool scopes")
        if (
            not isinstance(subject, str) or not subject.strip() or len(subject) > 256
            or not isinstance(scope, str) or not scope.strip() or len(scope) > 128
        ):
            raise ValueError("tool scope subject and name must be bounded")
        grant_id = str(uuid4())
        with self._connection_factory() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT set_config('app.tenant_id', %s, true)",
                    (context.tenant.tenant_id,),
                )
                cursor.execute(
                    """INSERT INTO core_tool_scope_grants
                       (grant_id, tenant_id, subject, scope, granted_by, expires_at)
                       VALUES (%s, %s, %s, %s, %s, %s)""",
                    (
                        grant_id, context.tenant.tenant_id, subject.strip(),
                        scope.strip(), context.principal.user_id, expires_at,
                    ),
                )
        return grant_id

    def revoke_scope(self, *, context: PrincipalContext, grant_id: str) -> bool:
        if not isinstance(context, PrincipalContext) or not context.principal.is_admin:
            raise PermissionError("administrator identity is required to revoke tool scopes")
        if not isinstance(grant_id, str) or not grant_id.strip() or len(grant_id) > 64:
            raise ValueError("grant_id must be bounded")
        with self._connection_factory() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT set_config('app.tenant_id', %s, true)",
                    (context.tenant.tenant_id,),
                )
                cursor.execute(
                    """UPDATE core_tool_scope_grants SET revoked_at=now()
                       WHERE grant_id=%s AND tenant_id=%s AND revoked_at IS NULL
                       RETURNING grant_id""",
                    (grant_id, context.tenant.tenant_id),
                )
                return cursor.fetchone() is not None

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
    """Issue and atomically consume approvals bound to exact invocation arguments."""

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
        arguments: Mapping[str, Any],
        expires_in_seconds: int = 120,
    ) -> str:
        if not isinstance(context, PrincipalContext):
            raise TypeError("authenticated PrincipalContext is required")
        self._validate_binding(invocation_id, tool_name)
        if not isinstance(arguments, Mapping):
            raise TypeError("approval arguments must be a JSON object")
        try:
            canonical_arguments = json.dumps(
                dict(arguments), ensure_ascii=False, allow_nan=False,
                sort_keys=True, separators=(",", ":"),
            ).encode("utf-8")
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("approval arguments must be finite JSON-compatible values") from exc
        if len(canonical_arguments) > 64 * 1024:
            raise ValueError("approval arguments exceed the 64 KiB limit")
        arguments_sha256 = hashlib.sha256(canonical_arguments).hexdigest()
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
                       (token_sha256, tenant_id, subject, invocation_id, tool_name,
                        arguments_sha256, expires_at)
                       VALUES (%s, %s, %s, %s, %s, %s, now() + (%s * interval '1 second'))""",
                    (
                        token_hash, context.tenant.tenant_id,
                        context.principal.user_id, invocation_id, tool_name,
                        arguments_sha256, expires_in_seconds,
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
        arguments = getattr(invocation, "arguments", None)
        if not isinstance(arguments, Mapping):
            return False
        try:
            canonical_arguments = json.dumps(
                dict(arguments), ensure_ascii=False, allow_nan=False,
                sort_keys=True, separators=(",", ":"),
            ).encode("utf-8")
        except (TypeError, ValueError, OverflowError):
            return False
        if len(canonical_arguments) > 64 * 1024:
            return False
        arguments_sha256 = hashlib.sha256(canonical_arguments).hexdigest()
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
                         AND arguments_sha256=%s
                         AND consumed_at IS NULL AND expires_at > now()
                       RETURNING token_sha256""",
                    (
                        token_hash, context.tenant.tenant_id,
                        context.principal.user_id, invocation_id, tool_name,
                        arguments_sha256,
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
