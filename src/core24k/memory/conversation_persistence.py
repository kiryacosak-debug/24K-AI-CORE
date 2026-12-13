"""SQLite-backed, tenant-scoped persistence for native conversation working memory."""
from __future__ import annotations
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator
from core24k.auth.session import PrincipalContext, require_same_tenant

class SQLiteConversationStore:
    """Persist bounded dialogue turns; never marks dialogue as verified knowledge."""
    def __init__(self, database_path: str | Path, *, timeout: float = 10.0) -> None:
        raw = str(database_path)
        if not raw or raw == ":memory:":
            raise ValueError("durable conversation storage requires a filesystem database path")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError("timeout must be positive")
        self.database_path = str(Path(raw).expanduser())
        self.timeout = float(timeout)
        Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS conversation_turns (
                tenant_id TEXT NOT NULL, conversation_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL, created_at TEXT NOT NULL)""")
            db.execute("""CREATE INDEX IF NOT EXISTS idx_conversation_turns_scope
                ON conversation_turns(tenant_id, conversation_id, created_at)""")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.database_path, timeout=self.timeout)
        try:
            db.execute("PRAGMA journal_mode = WAL")
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _scope(context: PrincipalContext, conversation_id: str) -> tuple[str, str]:
        if not isinstance(context, PrincipalContext):
            raise TypeError("authenticated PrincipalContext is required")
        require_same_tenant(context.tenant.tenant_id, context)
        if not isinstance(conversation_id, str) or not conversation_id.strip():
            raise ValueError("conversation_id must be non-empty")
        return context.tenant.tenant_id, conversation_id.strip()

    def load(self, *, context: PrincipalContext, conversation_id: str,
             limit: int = 24) -> tuple[CognitiveConversationTurn, ...]:
        tenant_id, scope = self._scope(context, conversation_id)
        if type(limit) is not int or limit < 0:
            raise ValueError("limit must be a non-negative integer")
        if limit == 0:
            return ()
        with self._connect() as db:
            rows = db.execute(
                "SELECT role, content, created_at FROM conversation_turns "
                "WHERE tenant_id = ? AND conversation_id = ? "
                "ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (tenant_id, scope, limit),
            ).fetchall()
        from core24k.cognition.system import CognitiveConversationTurn
        return tuple(CognitiveConversationTurn(role, content, datetime.fromisoformat(created))
                     for role, content, created in reversed(rows))

    def append(self, turns: tuple[CognitiveConversationTurn, ...], *,
               context: PrincipalContext, conversation_id: str,
               max_turns: int = 24) -> int:
        tenant_id, scope = self._scope(context, conversation_id)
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
        with self._connect() as db:
            db.executemany(
                "INSERT INTO conversation_turns "
                "(tenant_id, conversation_id, role, content, created_at) VALUES (?, ?, ?, ?, ?)",
                [(tenant_id, scope, t.role, t.content,
                  t.created_at.astimezone(timezone.utc).isoformat()) for t in turns],
            )
            if max_turns == 0:
                db.execute("DELETE FROM conversation_turns WHERE tenant_id=? AND conversation_id=?",
                           (tenant_id, scope))
            else:
                db.execute("""DELETE FROM conversation_turns
                    WHERE tenant_id=? AND conversation_id=? AND rowid NOT IN (
                    SELECT rowid FROM conversation_turns
                    WHERE tenant_id=? AND conversation_id=?
                    ORDER BY created_at DESC, rowid DESC LIMIT ?)""",
                    (tenant_id, scope, tenant_id, scope, max_turns))
            count = db.execute(
                "SELECT COUNT(*) FROM conversation_turns WHERE tenant_id=? AND conversation_id=?",
                (tenant_id, scope)).fetchone()[0]
        return int(count)

    def clear(self, *, context: PrincipalContext, conversation_id: str) -> bool:
        tenant_id, scope = self._scope(context, conversation_id)
        with self._connect() as db:
            cursor = db.execute(
                "DELETE FROM conversation_turns WHERE tenant_id=? AND conversation_id=?",
                (tenant_id, scope))
        return cursor.rowcount > 0
