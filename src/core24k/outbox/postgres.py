"""PostgreSQL lease adapter for the transactional outbox."""
from __future__ import annotations
import json
from datetime import datetime, timezone
from typing import Any, Callable, ContextManager
from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.outbox.relay import OutboxEvent

ConnectionFactory = Callable[[], ContextManager[Any]]

def _dt(value: float) -> datetime:
    return datetime.fromtimestamp(value, tz=timezone.utc)

def _event(row: Any) -> OutboxEvent:
    payload = row[5] if isinstance(row[5], dict) else json.loads(row[5])
    return OutboxEvent(str(row[0]), str(row[1]), str(row[2]), str(row[3]),
        str(row[4]), payload, row[7].timestamp(), row[8].timestamp(), int(row[9]),
        row[10].timestamp() if row[10] else None, row[11], str(row[12]) if row[12] else None,
        row[13].timestamp() if row[13] else None, row[14])

_COLUMNS = """outbox_id, tenant_id, aggregate_type, aggregate_id, event_type,
event_payload, created_at, available_at, attempt_count, published_at,
lease_owner, lease_token, lease_expires_at, last_error_code"""

class PostgresOutboxRepository:
    def __init__(self, connection_factory: ConnectionFactory) -> None:
        self._connection_factory = connection_factory

    @staticmethod
    def _tenant(cursor: Any, context: PrincipalContext) -> None:
        cursor.execute("SELECT set_config('app.tenant_id', %s, true)", (context.tenant.tenant_id,))

    def claim_next(self, context: PrincipalContext, worker_id: str, now: float, lease_seconds: int) -> OutboxEvent | None:
        if not worker_id.strip() or not 1 <= lease_seconds <= 3600:
            raise ValueError("worker_id and lease duration are required")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._tenant(cursor, context)
                    cursor.execute(
                        f"""SELECT {_COLUMNS} FROM core_outbox
                        WHERE published_at IS NULL AND available_at <= %s
                        AND (lease_expires_at IS NULL OR lease_expires_at <= %s)
                        ORDER BY available_at, created_at LIMIT 1 FOR UPDATE SKIP LOCKED""",
                        (_dt(now), _dt(now)))
                    row = cursor.fetchone()
                    if row is None:
                        return None
                    event = _event(row)
                    cursor.execute(
                        f"""UPDATE core_outbox SET lease_owner=%s, lease_token=gen_random_uuid(),
                        lease_expires_at=%s, attempt_count=attempt_count+1
                        WHERE outbox_id=%s RETURNING {_COLUMNS}""",
                        (worker_id, _dt(now + lease_seconds), event.outbox_id))
                    return _event(cursor.fetchone())

    def mark_published(self, event_id: str, lease_token: str, context: PrincipalContext, now: float) -> OutboxEvent:
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._tenant(cursor, context)
                    cursor.execute(
                        f"""UPDATE core_outbox SET published_at=%s, lease_owner=NULL,
                        lease_token=NULL, lease_expires_at=NULL
                        WHERE outbox_id=%s AND tenant_id=%s AND lease_token=%s
                        AND lease_expires_at>%s AND published_at IS NULL RETURNING {_COLUMNS}""",
                        (_dt(now), event_id, context.tenant.tenant_id, lease_token, _dt(now)))
                    row = cursor.fetchone()
                    if row is None:
                        raise RuntimeError("outbox lease lost")
                    return _event(row)

    def retry(self, event_id: str, lease_token: str, context: PrincipalContext, now: float, delay: float, error_code: str) -> OutboxEvent:
        if not 0 <= delay <= 86400 or not error_code or len(error_code) > 96:
            raise ValueError("bounded retry parameters required")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._tenant(cursor, context)
                    cursor.execute(
                        f"""UPDATE core_outbox SET available_at=%s, lease_owner=NULL,
                        lease_token=NULL, lease_expires_at=NULL, last_error_code=%s
                        WHERE outbox_id=%s AND tenant_id=%s AND lease_token=%s
                        AND lease_expires_at>%s AND published_at IS NULL RETURNING {_COLUMNS}""",
                        (_dt(now + delay), error_code, event_id, context.tenant.tenant_id, lease_token, _dt(now)))
                    row = cursor.fetchone()
                    if row is None:
                        raise RuntimeError("outbox lease lost")
                    return _event(row)
