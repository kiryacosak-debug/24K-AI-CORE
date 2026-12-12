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
from typing import Iterator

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
