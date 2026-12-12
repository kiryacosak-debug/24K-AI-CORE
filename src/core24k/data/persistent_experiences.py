"""Tenant-isolated SQLite persistence for rights-cleared cognitive experiences.

SQLite is a local durable adapter for development and single-host deployments.
Production multi-instance deployments should use a transactional shared database.
"""
from __future__ import annotations

import hashlib
import math
import sqlite3
import unicodedata
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator, Protocol, runtime_checkable

from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.data.cognitive_experiences import CognitiveExperienceCorpus, CognitiveTrainingExample


class SQLiteCognitiveExperienceStore:
    """Append-only, tenant-scoped experience repository."""

    def __init__(self, database_path: str | Path, *, timeout: float = 10.0) -> None:
        raw_path = str(database_path)
        if not raw_path:
            raise ValueError("database_path must be non-empty")
        if raw_path == ":memory:":
            raise ValueError("a durable experience store requires a filesystem database path")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(float(timeout)) or timeout <= 0:
            raise ValueError("timeout must be a positive finite number")
        self.database_path = str(Path(raw_path).expanduser())
        self.timeout = float(timeout)
        Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS cognitive_experiences (
                    tenant_id TEXT NOT NULL,
                    example_id TEXT NOT NULL,
                    group_id TEXT NOT NULL,
                    text TEXT NOT NULL,
                    text_sha256 TEXT NOT NULL,
                    action_id TEXT NOT NULL,
                    value_target REAL NOT NULL,
                    source TEXT NOT NULL,
                    license_id TEXT NOT NULL,
                    rights_verified INTEGER NOT NULL CHECK (rights_verified = 1),
                    PRIMARY KEY (tenant_id, example_id),
                    UNIQUE (tenant_id, text_sha256)
                )
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_cognitive_experiences_group
                ON cognitive_experiences (tenant_id, group_id)
            """)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database_path, timeout=self.timeout)
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA journal_mode = WAL")
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _tenant(context: PrincipalContext) -> str:
        if not isinstance(context, PrincipalContext):
            raise TypeError("authenticated PrincipalContext is required")
        require_same_tenant(context.tenant.tenant_id, context)
        return context.tenant.tenant_id

    @staticmethod
    def _digest(text: str) -> str:
        canonical = " ".join(unicodedata.normalize("NFC", text).split())
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def contains(self, example: CognitiveTrainingExample, *, context: PrincipalContext) -> bool:
        if not isinstance(example, CognitiveTrainingExample):
            raise TypeError("example must be a CognitiveTrainingExample")
        tenant_id = self._tenant(context)
        with self._connect() as connection:
            row = connection.execute("""
                SELECT 1 FROM cognitive_experiences
                WHERE tenant_id = ? AND (example_id = ? OR text_sha256 = ?)
                LIMIT 1
            """, (tenant_id, example.example_id, self._digest(example.text))).fetchone()
        return row is not None

    def append(self, example: CognitiveTrainingExample, *, context: PrincipalContext) -> None:
        if not isinstance(example, CognitiveTrainingExample):
            raise TypeError("example must be a CognitiveTrainingExample")
        if example.rights_verified is not True or not example.license_id.strip():
            raise PermissionError("persistent training data requires verified usage rights and license")
        tenant_id = self._tenant(context)
        try:
            with self._connect() as connection:
                connection.execute("""
                    INSERT INTO cognitive_experiences
                    (tenant_id, example_id, group_id, text, text_sha256, action_id,
                     value_target, source, license_id, rights_verified)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """, (tenant_id, example.example_id, example.group_id, example.text,
                      self._digest(example.text), example.action_id, example.value_target,
                      example.source, example.license_id))
        except sqlite3.IntegrityError as exc:
            raise ValueError("duplicate experience ID or canonical text in tenant corpus") from exc

    def append_corpus(self, corpus: CognitiveExperienceCorpus, *, context: PrincipalContext) -> int:
        if not isinstance(corpus, CognitiveExperienceCorpus):
            raise TypeError("corpus must be a CognitiveExperienceCorpus")
        tenant_id = self._tenant(context)
        rows = []
        for example in corpus.examples():
            if not example.rights_verified or not example.license_id.strip():
                raise PermissionError("persistent training data requires verified usage rights and license")
            rows.append((
                tenant_id, example.example_id, example.group_id, example.text,
                self._digest(example.text), example.action_id, example.value_target,
                example.source, example.license_id, 1,
            ))
        try:
            with self._connect() as connection:
                connection.executemany("""
                    INSERT INTO cognitive_experiences
                    (tenant_id, example_id, group_id, text, text_sha256, action_id,
                     value_target, source, license_id, rights_verified)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, rows)
        except sqlite3.IntegrityError as exc:
            raise ValueError("corpus contains duplicates or overlaps existing tenant experiences") from exc
        return len(rows)

    def load(self, *, context: PrincipalContext) -> CognitiveExperienceCorpus:
        tenant_id = self._tenant(context)
        corpus = CognitiveExperienceCorpus()
        with self._connect() as connection:
            rows = connection.execute("""
                SELECT example_id, group_id, text, action_id, value_target,
                       source, license_id, rights_verified
                FROM cognitive_experiences
                WHERE tenant_id = ? ORDER BY example_id
            """, (tenant_id,)).fetchall()
        for row in rows:
            if row[7] != 1:
                raise PermissionError("stored experience has no verified rights flag")
            corpus.add(CognitiveTrainingExample(
                example_id=row[0], group_id=row[1], text=row[2], action_id=row[3],
                value_target=float(row[4]), source=row[5], license_id=row[6],
                rights_verified=True,
            ))
        return corpus

    def count(self, *, context: PrincipalContext) -> int:
        tenant_id = self._tenant(context)
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) FROM cognitive_experiences WHERE tenant_id = ?",
                (tenant_id,),
            ).fetchone()
        return int(row[0])


@runtime_checkable
class CognitiveExperienceStore(Protocol):
    """Structural contract shared by local and multi-worker durable stores."""

    def contains(self, example: CognitiveTrainingExample, *, context: PrincipalContext) -> bool: ...
    def append(self, example: CognitiveTrainingExample, *, context: PrincipalContext) -> None: ...
    def append_corpus(self, corpus: CognitiveExperienceCorpus, *, context: PrincipalContext) -> int: ...
    def load(self, *, context: PrincipalContext) -> CognitiveExperienceCorpus: ...
    def count(self, *, context: PrincipalContext) -> int: ...


class PostgresCognitiveExperienceStore:
    """Shared, tenant-isolated PostgreSQL store for verified training experiences.

    The caller supplies a connection factory compatible with the repository's
    other PostgreSQL adapters. Every operation installs the authenticated tenant
    in the current transaction; database RLS remains the security boundary.
    """

    def __init__(self, connection_factory) -> None:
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
    def _install_tenant(cursor, context: PrincipalContext) -> None:
        cursor.execute(
            "SELECT set_config('app.tenant_id', %s, true)",
            (context.tenant.tenant_id,),
        )

    @staticmethod
    def _digest(text: str) -> str:
        canonical = " ".join(unicodedata.normalize("NFC", text).split())
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @classmethod
    def _row(cls, row) -> CognitiveTrainingExample:
        if not bool(row[7]):
            raise PermissionError("stored experience has no verified rights flag")
        return CognitiveTrainingExample(
            example_id=str(row[0]), group_id=str(row[1]), text=str(row[2]),
            action_id=str(row[3]), value_target=float(row[4]), source=str(row[5]),
            license_id=str(row[6]), rights_verified=True,
        )

    @classmethod
    def _values(cls, example: CognitiveTrainingExample, tenant_id: str):
        if not isinstance(example, CognitiveTrainingExample):
            raise TypeError("example must be a CognitiveTrainingExample")
        if example.rights_verified is not True or not example.license_id.strip():
            raise PermissionError("persistent training data requires verified usage rights and license")
        return (
            tenant_id, example.example_id, example.group_id, example.text,
            cls._digest(example.text), example.action_id, example.value_target,
            example.source, example.license_id, True,
        )

    def contains(self, example: CognitiveTrainingExample, *, context: PrincipalContext) -> bool:
        tenant_id = self._tenant(context)
        values = self._values(example, tenant_id)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        """SELECT 1 FROM core_cognitive_experiences
                        WHERE tenant_id=%s AND (example_id=%s OR text_sha256=%s)
                        LIMIT 1""",
                        (tenant_id, values[1], values[4]),
                    )
                    return cursor.fetchone() is not None

    def stage(self, example: CognitiveTrainingExample, *, context: PrincipalContext) -> None:
        """Durably register a verified experience, not yet eligible for training."""
        tenant_id = self._tenant(context)
        values = self._values(example, tenant_id)
        try:
            with self._connection_factory() as connection:
                with connection.transaction():
                    with connection.cursor() as cursor:
                        self._install_tenant(cursor, context)
                        cursor.execute(
                            """INSERT INTO core_cognitive_experiences
                            (tenant_id, example_id, group_id, text, text_sha256, action_id,
                             value_target, source, license_id, rights_verified, ingestion_state)
                            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'pending_memory')""",
                            values,
                        )
        except Exception as exc:
            if "unique" in str(exc).lower() or "duplicate" in str(exc).lower():
                raise ValueError("duplicate experience ID or canonical text in tenant corpus") from exc
            raise

    def mark_memory_committed(self, example_id: str, *, context: PrincipalContext) -> None:
        self._transition(example_id, "pending_memory", "memory_committed", context=context)

    def mark_ready_for_training(self, example_id: str, *, context: PrincipalContext) -> None:
        self._transition(example_id, "memory_committed", "ready_for_training", context=context)

    def _transition(self, example_id: str, expected: str, target: str, *, context: PrincipalContext) -> None:
        if not isinstance(example_id, str) or not example_id.strip():
            raise ValueError("example_id must be non-empty")
        tenant_id = self._tenant(context)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        """UPDATE core_cognitive_experiences SET ingestion_state=%s
                        WHERE tenant_id=%s AND example_id=%s AND ingestion_state=%s""",
                        (target, tenant_id, example_id, expected),
                    )
                    if getattr(cursor, "rowcount", 1) != 1:
                        raise ValueError(f"experience cannot transition from {expected} to {target}")

    def load_staged(self, *, context: PrincipalContext) -> tuple[tuple[CognitiveTrainingExample, str], ...]:
        """Load non-training staged records for deterministic recovery."""
        tenant_id = self._tenant(context)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        """SELECT example_id, group_id, text, action_id, value_target,
                                  source, license_id, rights_verified, ingestion_state
                        FROM core_cognitive_experiences
                        WHERE tenant_id=%s AND ingestion_state IN ('pending_memory','memory_committed')
                        ORDER BY created_at, example_id""",
                        (tenant_id,),
                    )
                    rows = cursor.fetchall()
        return tuple((self._row(row[:8]), str(row[8])) for row in rows)

    def recover_pending(
        self, *, context: PrincipalContext,
        reconcile_memory: Callable[[CognitiveTrainingExample], bool],
    ) -> tuple[str, ...]:
        """Finalize staged experiences after an idempotent memory reconciliation.

        The callback must verify or commit the exact experience in durable memory.
        Returning False leaves the row staged and excluded from all training reads.
        """
        if not callable(reconcile_memory):
            raise TypeError("reconcile_memory must be callable")
        recovered = []
        for example, state in self.load_staged(context=context):
            if state == "pending_memory":
                if reconcile_memory(example) is not True:
                    continue
                self.mark_memory_committed(example.example_id, context=context)
            self.mark_ready_for_training(example.example_id, context=context)
            recovered.append(example.example_id)
        return tuple(recovered)

    def pending_recovery(self, *, context: PrincipalContext) -> tuple[tuple[str, str], ...]:
        """Return staged records requiring memory consolidation or finalization."""
        tenant_id = self._tenant(context)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        """SELECT example_id, ingestion_state FROM core_cognitive_experiences
                        WHERE tenant_id=%s AND ingestion_state IN ('pending_memory','memory_committed')
                        ORDER BY created_at, example_id""",
                        (tenant_id,),
                    )
                    return tuple((str(row[0]), str(row[1])) for row in cursor.fetchall())

    def append(self, example: CognitiveTrainingExample, *, context: PrincipalContext) -> None:
        tenant_id = self._tenant(context)
        values = self._values(example, tenant_id)
        try:
            with self._connection_factory() as connection:
                with connection.transaction():
                    with connection.cursor() as cursor:
                        self._install_tenant(cursor, context)
                        cursor.execute(
                            """INSERT INTO core_cognitive_experiences
                            (tenant_id, example_id, group_id, text, text_sha256, action_id,
                             value_target, source, license_id, rights_verified, ingestion_state)
                            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'ready_for_training')""",
                            values,
                        )
        except Exception as exc:
            if "unique" in str(exc).lower() or "duplicate" in str(exc).lower():
                raise ValueError("duplicate experience ID or canonical text in tenant corpus") from exc
            raise

    def append_corpus(self, corpus: CognitiveExperienceCorpus, *, context: PrincipalContext) -> int:
        if not isinstance(corpus, CognitiveExperienceCorpus):
            raise TypeError("corpus must be a CognitiveExperienceCorpus")
        tenant_id = self._tenant(context)
        rows = [self._values(item, tenant_id) for item in corpus.examples()]
        try:
            with self._connection_factory() as connection:
                with connection.transaction():
                    with connection.cursor() as cursor:
                        self._install_tenant(cursor, context)
                        for row in rows:
                            cursor.execute(
                                """INSERT INTO core_cognitive_experiences
                                (tenant_id, example_id, group_id, text, text_sha256, action_id,
                                 value_target, source, license_id, rights_verified)
                                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                                row,
                            )
        except Exception as exc:
            if "unique" in str(exc).lower() or "duplicate" in str(exc).lower():
                raise ValueError("corpus contains duplicates or overlaps existing tenant experiences") from exc
            raise
        return len(rows)

    def load(self, *, context: PrincipalContext) -> CognitiveExperienceCorpus:
        tenant_id = self._tenant(context)
        corpus = CognitiveExperienceCorpus()
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        """SELECT example_id, group_id, text, action_id, value_target,
                                  source, license_id, rights_verified
                        FROM core_cognitive_experiences
                        WHERE tenant_id=%s AND ingestion_state='ready_for_training' ORDER BY example_id""",
                        (tenant_id,),
                    )
                    rows = cursor.fetchall()
        for row in rows:
            corpus.add(self._row(row))
        return corpus

    def count(self, *, context: PrincipalContext) -> int:
        tenant_id = self._tenant(context)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        "SELECT COUNT(*) FROM core_cognitive_experiences WHERE tenant_id=%s AND ingestion_state='ready_for_training'",
                        (tenant_id,),
                    )
                    row = cursor.fetchone()
        return int(row[0])
