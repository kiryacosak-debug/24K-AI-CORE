"""Tenant-scoped PostgreSQL persistence for rights-checked source records."""
from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Callable, ContextManager

from core24k.auth.session import PrincipalContext, require_same_tenant
from .retrieval import MemoryRecord, RetrievalHit, _tokens

ConnectionFactory = Callable[[], ContextManager[Any]]


class PostgresProvenanceMemory:
    """Append-only source-record store; tenant scope is enforced on every query."""

    def __init__(self, connection_factory: ConnectionFactory) -> None:
        if not callable(connection_factory):
            raise TypeError("connection_factory must be callable")
        self._connection_factory = connection_factory
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    cursor.execute("""
                        CREATE TABLE IF NOT EXISTS core_provenance_memory_records (
                            tenant_id TEXT NOT NULL,
                            memory_id TEXT NOT NULL,
                            content TEXT NOT NULL,
                            memory_type TEXT NOT NULL,
                            source TEXT NOT NULL,
                            license_id TEXT NOT NULL,
                            rights_verified BOOLEAN NOT NULL CHECK (rights_verified = TRUE),
                            provenance TEXT NOT NULL,
                            created_at TIMESTAMPTZ NOT NULL,
                            tags JSONB NOT NULL DEFAULT '[]'::jsonb,
                            confidence DOUBLE PRECISION NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
                            PRIMARY KEY (tenant_id, memory_id)
                        )
                    """)
                    cursor.execute("""
                        CREATE INDEX IF NOT EXISTS core_provenance_records_tenant_created
                        ON core_provenance_memory_records (tenant_id, created_at DESC)
                    """)
                    cursor.execute("ALTER TABLE core_provenance_memory_records ENABLE ROW LEVEL SECURITY")
                    cursor.execute("ALTER TABLE core_provenance_memory_records FORCE ROW LEVEL SECURITY")
                    cursor.execute("""
                        CREATE OR REPLACE FUNCTION core_reject_provenance_memory_mutation()
                        RETURNS trigger LANGUAGE plpgsql AS $
                        BEGIN
                            RAISE EXCEPTION 'core_provenance_memory_records is append-only';
                        END;
                        $
                    """)
                    cursor.execute("""
                        DROP TRIGGER IF EXISTS core_provenance_memory_records_immutable
                        ON core_provenance_memory_records
                    """)
                    cursor.execute("""
                        CREATE TRIGGER core_provenance_memory_records_immutable
                        BEFORE UPDATE OR DELETE ON core_provenance_memory_records
                        FOR EACH ROW EXECUTE FUNCTION core_reject_provenance_memory_mutation()
                    """)
                    cursor.execute("""
                        DROP POLICY IF EXISTS core_provenance_memory_records_tenant
                        ON core_provenance_memory_records
                    """)
                    cursor.execute("""
                        CREATE POLICY core_provenance_memory_records_tenant
                        ON core_provenance_memory_records
                        USING (tenant_id = current_setting('app.tenant_id', true))
                        WITH CHECK (tenant_id = current_setting('app.tenant_id', true))
                    """)

    @staticmethod
    def _authorize(context: PrincipalContext) -> str:
        if not isinstance(context, PrincipalContext):
            raise TypeError("authenticated PrincipalContext is required")
        require_same_tenant(context.tenant.tenant_id, context)
        return context.tenant.tenant_id

    @staticmethod
    def _install_tenant(cursor: Any, tenant_id: str) -> None:
        cursor.execute("SELECT set_config('app.tenant_id', %s, true)", (tenant_id,))

    def add(self, record: MemoryRecord, *, context: PrincipalContext) -> None:
        tenant_id = self._authorize(context)
        if not isinstance(record, MemoryRecord):
            raise TypeError("record must be a MemoryRecord")
        if record.tenant_id != tenant_id:
            raise PermissionError("source record belongs to another tenant")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, tenant_id)
                    cursor.execute("""
                        INSERT INTO core_provenance_memory_records
                            (tenant_id, memory_id, content, memory_type, source,
                             license_id, rights_verified, provenance, created_at,
                             tags, confidence)
                        VALUES (%s, %s, %s, %s, %s, %s, TRUE, %s, %s, %s::jsonb, %s)
                    """, (
                        tenant_id, record.memory_id, record.content,
                        record.memory_type, record.source, record.license_id,
                        record.provenance, record.created_at,
                        json.dumps(list(record.tags)), record.confidence,
                    ))

    def extend(self, records: tuple[MemoryRecord, ...], *, context: PrincipalContext) -> None:
        """Atomically append a bounded batch of tenant-owned source chunks."""
        tenant_id = self._authorize(context)
        if not isinstance(records, tuple) or not records:
            raise ValueError("records must be a non-empty tuple")
        if any(not isinstance(record, MemoryRecord) for record in records):
            raise TypeError("all records must be MemoryRecord instances")
        if any(record.tenant_id != tenant_id for record in records):
            raise PermissionError("source batch contains a record from another tenant")
        identifiers = [record.memory_id for record in records]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("source batch contains duplicate memory IDs")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, tenant_id)
                    for record in records:
                        cursor.execute("""
                            INSERT INTO core_provenance_memory_records
                                (tenant_id, memory_id, content, memory_type, source,
                                 license_id, rights_verified, provenance, created_at,
                                 tags, confidence)
                            VALUES (%s, %s, %s, %s, %s, %s, TRUE, %s, %s, %s::jsonb, %s)
                            ON CONFLICT (tenant_id, memory_id) DO NOTHING
                        """, (
                            tenant_id, record.memory_id, record.content,
                            record.memory_type, record.source, record.license_id,
                            record.provenance, record.created_at,
                            json.dumps(list(record.tags)), record.confidence,
                        ))
                        if cursor.rowcount == 0:
                            cursor.execute("""
                                SELECT content, memory_type, source, license_id,
                                       rights_verified, provenance, created_at, tags, confidence
                                FROM core_provenance_memory_records
                                WHERE tenant_id=%s AND memory_id=%s
                            """, (tenant_id, record.memory_id))
                            existing = cursor.fetchone()
                            if existing is None:
                                raise RuntimeError("provenance idempotency record disappeared")
                            stored_tags = existing[7] if isinstance(existing[7], list) else json.loads(existing[7])
                            if (
                                existing[0] != record.content
                                or existing[1] != record.memory_type
                                or existing[2] != record.source
                                or existing[3] != record.license_id
                                or existing[4] is not True
                                or existing[5] != record.provenance
                                or existing[6] != record.created_at
                                or tuple(stored_tags) != record.tags
                                or float(existing[8]) != record.confidence
                            ):
                                raise ValueError("provenance memory ID already exists with different immutable content")

    def retrieve(
        self, query: str, *, tenant_id: str, limit: int = 5,
        memory_types: tuple[str, ...] | None = None,
        require_verified: bool = True, context: PrincipalContext | None = None,
    ) -> tuple[RetrievalHit, ...]:
        if context is None:
            raise TypeError("authenticated PrincipalContext is required for persistent retrieval")
        authorized_tenant = self._authorize(context)
        if tenant_id != authorized_tenant:
            raise PermissionError("retrieval tenant does not match authenticated context")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be non-empty")
        if type(limit) is not int or limit < 0:
            raise ValueError("limit must be a non-negative integer")
        if not isinstance(require_verified, bool):
            raise ValueError("require_verified must be boolean")
        if memory_types is not None and (
            isinstance(memory_types, str)
            or not isinstance(memory_types, tuple)
            or any(not isinstance(item, str) or not item.strip() for item in memory_types)
        ):
            raise ValueError("memory_types must be a tuple of non-empty strings")
        terms = _tokens(query)
        if not terms or limit == 0:
            return ()
        predicates = []
        parameters: list[Any] = [tenant_id]
        for term in sorted(terms):
            predicates.append("(content ILIKE %s OR tags::text ILIKE %s)")
            pattern = "%" + term + "%"
            parameters.extend((pattern, pattern))
        sql = """
            SELECT memory_id, tenant_id, content, memory_type, source,
                   license_id, rights_verified, provenance, created_at,
                   tags, confidence
            FROM core_provenance_memory_records
            WHERE tenant_id = %s AND (""" + " OR ".join(predicates) + ")"
        if require_verified:
            sql += " AND rights_verified = TRUE"
        if memory_types is not None:
            sql += " AND memory_type = ANY(%s)"
            parameters.append(list(memory_types))
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, tenant_id)
                    cursor.execute(sql, tuple(parameters))
                    rows = cursor.fetchall()
        hits = []
        for row in rows:
            tags_value = row[9] if isinstance(row[9], (list, tuple)) else json.loads(row[9])
            record = MemoryRecord(
                memory_id=row[0], tenant_id=row[1], content=row[2],
                memory_type=row[3], source=row[4], license_id=row[5],
                rights_verified=row[6], provenance=row[7], created_at=row[8],
                tags=tuple(tags_value), confidence=float(row[10]),
            )
            matched = terms.intersection(_tokens(record.content) | frozenset(record.tags))
            if not matched:
                continue
            content_matches = len(terms.intersection(_tokens(record.content)))
            tag_matches = len(terms.intersection(record.tags))
            score = ((content_matches + 1.5 * tag_matches) / len(terms)) * record.confidence
            hits.append(RetrievalHit(record, score, tuple(sorted(matched))))
        hits.sort(key=lambda hit: (
            -hit.score, -hit.record.created_at.timestamp(), hit.record.memory_id,
        ))
        return tuple(hits[:limit])
