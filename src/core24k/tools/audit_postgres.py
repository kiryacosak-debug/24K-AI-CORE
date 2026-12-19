"""PostgreSQL tenant-scoped append-only audit sink for tool execution."""
from __future__ import annotations

from typing import Any, Callable, ContextManager

from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.tools.runtime import (
    ToolAuditEvent, ToolAuthorizer, ToolExecutionBoundary, ToolExecutor, ToolRegistry,
)


class PostgresToolAuditStore:
    """Persist only bounded audit metadata and payload digests, never raw arguments."""

    def __init__(self, connection_factory: Callable[[], ContextManager[Any]]) -> None:
        if not callable(connection_factory):
            raise TypeError("connection_factory must be callable")
        self._connection_factory = connection_factory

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

    def append(self, event: ToolAuditEvent, *, context: PrincipalContext) -> None:
        if not isinstance(event, ToolAuditEvent):
            raise TypeError("event must be a ToolAuditEvent")
        tenant = self._tenant(context)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    try:
                        cursor.execute(
                            """INSERT INTO core_tool_audit_events (
                                tenant_id, event_id, invocation_id, tool_name,
                                tool_version, risk, phase, occurred_at,
                                arguments_sha256, result_sha256, reason_code
                            ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                            (
                                tenant, event.event_id, event.invocation_id,
                                event.tool_name, event.tool_version, event.risk,
                                event.phase, event.occurred_at,
                                event.arguments_sha256, event.result_sha256,
                                event.reason_code,
                            ),
                        )
                    except Exception as exc:
                        if getattr(exc, "sqlstate", None) == "23505":
                            raise ValueError("duplicate tool audit event ID") from exc
                        raise

    def count(self, *, context: PrincipalContext) -> int:
        tenant = self._tenant(context)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        "SELECT COUNT(*) FROM core_tool_audit_events WHERE tenant_id=%s",
                        (tenant,),
                    )
                    return int(cursor.fetchone()[0])


def build_postgres_tool_executor(
    registry: ToolRegistry,
    authorizer: ToolAuthorizer,
    *,
    connection_factory: Callable[[], ContextManager[Any]],
    execution_boundary: ToolExecutionBoundary | None = None,
    max_argument_bytes: int = 64 * 1024,
    max_result_bytes: int = 256 * 1024,
) -> ToolExecutor:
    """Construct a tool executor that cannot run without durable PostgreSQL audit."""
    return ToolExecutor(
        registry, authorizer,
        max_argument_bytes=max_argument_bytes,
        max_result_bytes=max_result_bytes,
        execution_boundary=execution_boundary,
        audit_sink=PostgresToolAuditStore(connection_factory),
    )



def build_bubblewrap_postgres_tool_executor(
    registry: ToolRegistry,
    authorizer: ToolAuthorizer,
    *,
    connection_factory: Callable[[], ContextManager[Any]],
    bubblewrap_path: str | None = None,
    python_executable: str | None = None,
    source_root: str | None = None,
    max_argument_bytes: int = 64 * 1024,
    max_result_bytes: int = 256 * 1024,
) -> ToolExecutor:
    """Compose durable audit with Linux namespace/process isolation for risky tools."""
    from core24k.tools.bubblewrap import BubblewrapToolExecutionBoundary

    boundary = BubblewrapToolExecutionBoundary(
        bubblewrap_path=bubblewrap_path,
        python_executable=python_executable,
        source_root=source_root,
    )
    return build_postgres_tool_executor(
        registry, authorizer, connection_factory=connection_factory,
        execution_boundary=boundary,
        max_argument_bytes=max_argument_bytes,
        max_result_bytes=max_result_bytes,
    )
