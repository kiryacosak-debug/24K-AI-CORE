"""PostgreSQL tenant-scoped bounded working memory for cognitive conversations."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable, ContextManager

from core24k.auth.session import PrincipalContext, require_same_tenant

ConnectionFactory = Callable[[], ContextManager[Any]]


class PostgresConversationStore:
    """Persist dialogue context without treating it as verified semantic knowledge."""

    def __init__(self, connection_factory: ConnectionFactory) -> None:
        if not callable(connection_factory):
            raise TypeError("connection_factory must be callable")
        self._connection_factory = connection_factory

    @staticmethod
    def _scope(context: PrincipalContext, conversation_id: str) -> tuple[str, str]:
        if not isinstance(context, PrincipalContext):
            raise TypeError("authenticated PrincipalContext is required")
        require_same_tenant(context.tenant.tenant_id, context)
        if not isinstance(conversation_id, str) or not conversation_id.strip():
            raise ValueError("conversation_id must be non-empty")
        return context.tenant.tenant_id, conversation_id.strip()

    @staticmethod
    def _install_tenant(cursor: Any, context: PrincipalContext) -> None:
        cursor.execute("SELECT set_config('app.tenant_id', %s, true)",
                       (context.tenant.tenant_id,))

    def load(self, *, context: PrincipalContext, conversation_id: str,
             limit: int = 24) -> tuple[Any, ...]:
        tenant, scope = self._scope(context, conversation_id)
        if type(limit) is not int or limit < 0:
            raise ValueError("limit must be a non-negative integer")
        if limit == 0:
            return ()
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute("""
                        SELECT role, content, created_at
                        FROM core_conversation_turns
                        WHERE tenant_id = %s AND conversation_id = %s
                        ORDER BY created_at DESC, turn_id DESC LIMIT %s
                    """, (tenant, scope, limit))
                    rows = cursor.fetchall()
        from core24k.cognition.system import CognitiveConversationTurn
        return tuple(CognitiveConversationTurn(
            str(role), str(content),
            created_at if isinstance(created_at, datetime)
            else datetime.fromisoformat(str(created_at)),
        ) for role, content, created_at in reversed(rows))

    def append(self, turns: tuple[Any, ...], *, context: PrincipalContext,
               conversation_id: str, max_turns: int = 24) -> int:
        tenant, scope = self._scope(context, conversation_id)
        if type(max_turns) is not int or max_turns < 0:
            raise ValueError("max_turns must be a non-negative integer")
        from core24k.cognition.system import CognitiveConversationTurn
        if not isinstance(turns, tuple) or any(
            not isinstance(turn, CognitiveConversationTurn)
            or turn.role not in {"user", "assistant"}
            or not isinstance(turn.content, str)
            or not isinstance(turn.created_at, datetime)
            or turn.created_at.tzinfo is None for turn in turns
        ):
            raise TypeError("turns must be a tuple of valid conversation turns")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    if turns:
                        cursor.executemany("""
                            INSERT INTO core_conversation_turns
                                (tenant_id, conversation_id, role, content, created_at)
                            VALUES (%s, %s, %s, %s, %s)
                        """, [(tenant, scope, turn.role, turn.content,
                               turn.created_at.astimezone(timezone.utc)) for turn in turns])
                    if max_turns == 0:
                        cursor.execute("""
                            DELETE FROM core_conversation_turns
                            WHERE tenant_id = %s AND conversation_id = %s
                        """, (tenant, scope))
                    else:
                        cursor.execute("""
                            DELETE FROM core_conversation_turns
                            WHERE tenant_id = %s AND conversation_id = %s
                              AND turn_id NOT IN (
                                SELECT turn_id FROM core_conversation_turns
                                WHERE tenant_id = %s AND conversation_id = %s
                                ORDER BY created_at DESC, turn_id DESC LIMIT %s
                              )
                        """, (tenant, scope, tenant, scope, max_turns))
                    cursor.execute("""
                        SELECT COUNT(*) FROM core_conversation_turns
                        WHERE tenant_id = %s AND conversation_id = %s
                    """, (tenant, scope))
                    return int(cursor.fetchone()[0])

    def list_conversations(self, *, context: PrincipalContext, limit: int = 30) -> tuple[dict[str, Any], ...]:
        """List bounded conversation summaries for the authenticated tenant."""
        tenant = context.tenant.tenant_id
        if not isinstance(context, PrincipalContext):
            raise TypeError("authenticated PrincipalContext is required")
        require_same_tenant(tenant, context)
        if type(limit) is not int or limit < 1 or limit > 100:
            raise ValueError("limit must be between 1 and 100")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute("""
                        SELECT conversation_id,
                               MAX(created_at) AS updated_at,
                               COUNT(*) AS turn_count,
                               (ARRAY_AGG(content ORDER BY created_at DESC, turn_id DESC))[1]
                                   AS last_message
                        FROM core_conversation_turns
                        WHERE tenant_id = %s
                        GROUP BY conversation_id
                        ORDER BY updated_at DESC
                        LIMIT %s
                    """, (tenant, limit))
                    rows = cursor.fetchall()
        return tuple({
            "conversation_id": str(row[0]),
            "updated_at": row[1].isoformat() if isinstance(row[1], datetime) else str(row[1]),
            "turn_count": int(row[2]),
            "last_message": str(row[3])[:240],
        } for row in rows)

    def clear(self, *, context: PrincipalContext, conversation_id: str) -> bool:
        tenant, scope = self._scope(context, conversation_id)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute("""
                        DELETE FROM core_conversation_turns
                        WHERE tenant_id = %s AND conversation_id = %s
                    """, (tenant, scope))
                    return cursor.rowcount > 0
