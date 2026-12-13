"""Durable tenant-scoped persistence for evidence-linked semantic memory."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.memory.cognitive import CognitiveMemory
from core24k.memory.semantic import Concept, SemanticRelation


class SQLiteSemanticMemoryStore:
    """Atomically persist semantic concepts, assertions, and verified episode IDs.

    Every snapshot is isolated by authenticated tenant and an explicit model
    context. Contradictory assertions are preserved; no relation is promoted
    to truth by storage or restoration.
    """

    def __init__(self, database_path: str | Path, *, timeout: float = 10.0) -> None:
        raw = str(database_path)
        if not raw or raw == ":memory:":
            raise ValueError("durable semantic storage requires a filesystem database path")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError("timeout must be positive")
        self.database_path = str(Path(raw).expanduser())
        self.timeout = float(timeout)
        Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS semantic_memory_snapshots (
                    tenant_id TEXT NOT NULL,
                    context_ref TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    revision INTEGER NOT NULL DEFAULT 1,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (tenant_id, context_ref)
                )
            """)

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
    def _scope(context: PrincipalContext, context_ref: str) -> tuple[str, str]:
        if not isinstance(context, PrincipalContext):
            raise TypeError("authenticated PrincipalContext is required")
        require_same_tenant(context.tenant.tenant_id, context)
        if not isinstance(context_ref, str) or not context_ref.strip():
            raise ValueError("context_ref must be non-empty")
        return context.tenant.tenant_id, context_ref.strip()

    @staticmethod
    def _snapshot(memory: CognitiveMemory, context_ref: str) -> dict:
        if not isinstance(memory, CognitiveMemory):
            raise TypeError("memory must be a CognitiveMemory")
        concepts = [
            {"concept_id": item.concept_id, "label": item.label, "kind": item.kind}
            for item in memory.semantic.concepts()
        ]
        relations = [
            {
                "assertion_id": item.assertion_id,
                "subject_id": item.subject_id,
                "predicate": item.predicate,
                "object_id": item.object_id,
                "source": item.source,
                "evidence_id": item.evidence_id,
                "polarity": item.polarity,
                "context_ref": item.context_ref,
            }
            for item in memory.semantic.relations(context_ref=context_ref)
        ]
        return {
            "schema_version": 1,
            "concepts": concepts,
            "relations": relations,
            "verified_episode_ids": list(memory.verified_episode_ids(context_ref=context_ref)),
        }

    def save(self, memory: CognitiveMemory, *, context: PrincipalContext,
             context_ref: str) -> int:
        tenant_id, scope = self._scope(context, context_ref)
        payload = json.dumps(
            self._snapshot(memory, scope), sort_keys=True,
            separators=(",", ":"), allow_nan=False,
        )
        with self._connect() as db:
            db.execute("""
                INSERT INTO semantic_memory_snapshots
                    (tenant_id, context_ref, state_json, revision, updated_at)
                VALUES (?, ?, ?, 1, CURRENT_TIMESTAMP)
                ON CONFLICT(tenant_id, context_ref) DO UPDATE SET
                    state_json = excluded.state_json,
                    revision = semantic_memory_snapshots.revision + 1,
                    updated_at = CURRENT_TIMESTAMP
            """, (tenant_id, scope, payload))
            row = db.execute(
                "SELECT revision FROM semantic_memory_snapshots "
                "WHERE tenant_id = ? AND context_ref = ?",
                (tenant_id, scope),
            ).fetchone()
        return int(row[0])

    def restore(self, memory: CognitiveMemory, *, context: PrincipalContext,
                context_ref: str) -> int:
        tenant_id, scope = self._scope(context, context_ref)
        if not isinstance(memory, CognitiveMemory):
            raise TypeError("memory must be a CognitiveMemory")
        with self._connect() as db:
            row = db.execute(
                "SELECT state_json, revision FROM semantic_memory_snapshots "
                "WHERE tenant_id = ? AND context_ref = ?",
                (tenant_id, scope),
            ).fetchone()
        if row is None:
            return 0
        state = json.loads(row[0])
        if state.get("schema_version") != 1:
            raise ValueError("unsupported semantic memory snapshot schema")
        concepts = tuple(Concept(**item) for item in state.get("concepts", ()))
        relations = tuple(SemanticRelation(**item) for item in state.get("relations", ()))
        # Validate the complete graph in an isolated candidate before mutating live memory.
        from core24k.memory.semantic import SemanticMemory
        candidate = SemanticMemory()
        for concept in concepts:
            candidate.add_concept(concept)
        candidate.extend_relations(relations)
        for concept in candidate.concepts():
            memory.semantic.add_concept(concept)
        memory.semantic.extend_relations(
            item for item in candidate.relations()
            if not any(existing.assertion_id == item.assertion_id
                       for existing in memory.semantic.relations())
        )
        memory._verified_episode_ids[scope] = set(state.get("verified_episode_ids", ()))
        return int(row[1])
