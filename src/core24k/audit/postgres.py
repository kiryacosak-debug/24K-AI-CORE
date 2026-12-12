"""PostgreSQL append-only audit repository with tenant RLS and hash chaining."""
from __future__ import annotations

import json
from typing import Any, Callable, ContextManager

from core24k.audit.events import (
    AuditEvent,
    AuditEventDraft,
    AuditLogError,
    ResourceVersion,
    _seal,
    _validate_draft,
)
from core24k.auth.session import PrincipalContext

ConnectionFactory = Callable[[], ContextManager[Any]]


class PostgresAuditRepository:
    """Uses row locks to serialize each tenant's hash chain and resource version."""

    def __init__(self, connection_factory: ConnectionFactory) -> None:
        self._connection_factory = connection_factory

    @staticmethod
    def _install_tenant(cursor: Any, context: PrincipalContext) -> None:
        cursor.execute(
            "SELECT set_config('app.tenant_id', %s, true)",
            (context.tenant.tenant_id,),
        )

    def append(self, draft: AuditEventDraft, context: PrincipalContext) -> AuditEvent:
        _validate_draft(draft, context)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        """
                        INSERT INTO core_audit_heads (tenant_id, last_sequence, last_hash)
                        VALUES (%s, 0, %s)
                        ON CONFLICT (tenant_id) DO NOTHING
                        """,
                        (draft.tenant_id, "0" * 64),
                    )
                    cursor.execute(
                        """
                        SELECT last_sequence, last_hash
                        FROM core_audit_heads
                        WHERE tenant_id = %s
                        FOR UPDATE
                        """,
                        (draft.tenant_id,),
                    )
                    head = cursor.fetchone()
                    if head is None:
                        raise AuditLogError("audit chain head is unavailable")
                    sequence, previous_hash = int(head[0]), str(head[1])
                    cursor.execute(
                        """
                        INSERT INTO core_resource_versions (
                            tenant_id, resource_type, resource_id, version,
                            event_id, content_sha256
                        )
                        VALUES (%s, %s, %s, 1, gen_random_uuid(), NULL)
                        ON CONFLICT (tenant_id, resource_type, resource_id)
                        DO NOTHING
                        RETURNING version
                        """,
                        (draft.tenant_id, draft.resource_type, draft.resource_id),
                    )
                    inserted_version = cursor.fetchone()
                    if inserted_version is not None:
                        version = int(inserted_version[0])
                    else:
                        cursor.execute(
                            """
                            SELECT version
                            FROM core_resource_versions
                            WHERE tenant_id = %s AND resource_type = %s AND resource_id = %s
                            FOR UPDATE
                            """,
                            (draft.tenant_id, draft.resource_type, draft.resource_id),
                        )
                        version_row = cursor.fetchone()
                        if version_row is None:
                            raise AuditLogError("resource version row is unavailable")
                        version = int(version_row[0]) + 1
                    event = _seal(
                        draft, version=version, sequence=sequence + 1,
                        previous_hash=previous_hash,
                    )
                    digest = event.metadata.get("content_sha256")
                    cursor.execute(
                        """
                        INSERT INTO core_audit_events (
                            event_id, tenant_id, actor_subject, action, resource_type,
                            resource_id, resource_version, metadata, created_at,
                            sequence, previous_hash, event_hash
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s)
                        """,
                        (
                            event.event_id, event.tenant_id, event.actor_subject,
                            event.action, event.resource_type, event.resource_id,
                            event.resource_version,
                            json.dumps(dict(event.metadata)), event.created_at,
                            event.sequence, event.previous_hash, event.event_hash,
                        ),
                    )
                    cursor.execute(
                        """
                        UPDATE core_resource_versions
                        SET version = %s, event_id = %s, content_sha256 = %s,
                            created_at = %s
                        WHERE tenant_id = %s AND resource_type = %s AND resource_id = %s
                        """,
                        (
                            version, event.event_id, digest, event.created_at,
                            draft.tenant_id, draft.resource_type, draft.resource_id,
                        ),
                    )
                    cursor.execute(
                        """
                        UPDATE core_audit_heads
                        SET last_sequence = %s, last_hash = %s
                        WHERE tenant_id = %s
                        """,
                        (event.sequence, event.event_hash, draft.tenant_id),
                    )
                    return event

    def list_for_resource(
        self, resource_type: str, resource_id: str, context: PrincipalContext
    ) -> tuple[AuditEvent, ...]:
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        """
                        SELECT event_id, tenant_id, actor_subject, action, resource_type,
                               resource_id, resource_version, metadata, created_at,
                               sequence, previous_hash, event_hash
                        FROM core_audit_events
                        WHERE resource_type = %s AND resource_id = %s
                        ORDER BY sequence ASC
                        """,
                        (resource_type, resource_id),
                    )
                    rows = cursor.fetchall()
                    return tuple(
                        AuditEvent(
                            event_id=str(row[0]), tenant_id=str(row[1]),
                            actor_subject=str(row[2]), action=str(row[3]),
                            resource_type=str(row[4]), resource_id=str(row[5]),
                            resource_version=int(row[6]),
                            metadata=row[7] if isinstance(row[7], dict) else json.loads(row[7]),
                            created_at=row[8].isoformat() if hasattr(row[8], "isoformat") else str(row[8]),
                            sequence=int(row[9]), previous_hash=str(row[10]),
                            event_hash=str(row[11]),
                        )
                        for row in rows
                    )

    def verify_chain(self, context: PrincipalContext) -> bool:
        from core24k.audit.events import _hash_event

        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        """
                        SELECT event_id, tenant_id, actor_subject, action, resource_type,
                               resource_id, resource_version, metadata, created_at,
                               sequence, previous_hash, event_hash
                        FROM core_audit_events ORDER BY sequence ASC
                        """
                    )
                    rows = cursor.fetchall()
                    previous = "0" * 64
                    for expected, row in enumerate(rows, 1):
                        event = AuditEvent(
                            event_id=str(row[0]), tenant_id=str(row[1]),
                            actor_subject=str(row[2]), action=str(row[3]),
                            resource_type=str(row[4]), resource_id=str(row[5]),
                            resource_version=int(row[6]),
                            metadata=row[7] if isinstance(row[7], dict) else json.loads(row[7]),
                            created_at=row[8].isoformat() if hasattr(row[8], "isoformat") else str(row[8]),
                            sequence=int(row[9]), previous_hash=str(row[10]),
                            event_hash=str(row[11]),
                        )
                        if event.sequence != expected or event.previous_hash != previous:
                            return False
                        if _hash_event(event) != event.event_hash:
                            return False
                        previous = event.event_hash
                    return True

    def versions_for_resource(
        self, resource_type: str, resource_id: str, context: PrincipalContext
    ) -> tuple[ResourceVersion, ...]:
        events = self.list_for_resource(resource_type, resource_id, context)
        return tuple(
            ResourceVersion(
                tenant_id=event.tenant_id,
                resource_type=event.resource_type,
                resource_id=event.resource_id,
                version=event.resource_version,
                event_id=event.event_id,
                content_sha256=event.metadata.get("content_sha256"),
                created_at=event.created_at,
            )
            for event in events
        )
