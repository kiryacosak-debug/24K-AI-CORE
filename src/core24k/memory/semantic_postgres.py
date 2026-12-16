"""Tenant-scoped PostgreSQL persistence for the unified semantic memory graph."""
from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Callable, ContextManager

from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.cognition.beliefs import Evidence, Proposition
from core24k.memory.cognitive import CognitiveMemory, DecisionForecastRecord
from core24k.memory.episodic import Episode
from core24k.memory.semantic import Concept, SemanticRelation

ConnectionFactory = Callable[[], ContextManager[Any]]


class PostgresSemanticMemoryStore:
    """Atomic JSONB snapshots with tenant RLS and optimistic revision support."""

    def __init__(self, connection_factory: ConnectionFactory) -> None:
        if not callable(connection_factory):
            raise TypeError("connection_factory must be callable")
        self._connection_factory = connection_factory

    @staticmethod
    def _scope(context: PrincipalContext, context_ref: str) -> tuple[str, str]:
        if not isinstance(context, PrincipalContext):
            raise TypeError("authenticated PrincipalContext is required")
        require_same_tenant(context.tenant.tenant_id, context)
        if not isinstance(context_ref, str) or not context_ref.strip():
            raise ValueError("context_ref must be non-empty")
        return context.tenant.tenant_id, context_ref.strip()

    @staticmethod
    def _install_tenant(cursor: Any, context: PrincipalContext) -> None:
        cursor.execute("SELECT set_config('app.tenant_id', %s, true)",
                       (context.tenant.tenant_id,))

    def save(self, memory: CognitiveMemory, *, context: PrincipalContext,
             context_ref: str, expected_revision: int | None = None) -> int:
        tenant, scope = self._scope(context, context_ref)
        if not isinstance(memory, CognitiveMemory):
            raise TypeError("memory must be a CognitiveMemory")
        from core24k.memory.semantic_persistence import SQLiteSemanticMemoryStore
        payload = json.dumps(SQLiteSemanticMemoryStore._snapshot(memory, scope),
                             sort_keys=True, separators=(",", ":"), allow_nan=False)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    if expected_revision is None:
                        cursor.execute("""
                            INSERT INTO core_semantic_memory_snapshots
                                (tenant_id, context_ref, state_json, revision, updated_at)
                            VALUES (%s, %s, %s::jsonb, 1, now())
                            ON CONFLICT (tenant_id, context_ref) DO UPDATE SET
                                state_json = EXCLUDED.state_json,
                                revision = core_semantic_memory_snapshots.revision + 1,
                                updated_at = now()
                            RETURNING revision
                        """, (tenant, scope, payload))
                    else:
                        if type(expected_revision) is not int or expected_revision < 0:
                            raise ValueError("expected_revision must be a non-negative integer")
                        cursor.execute("""
                            INSERT INTO core_semantic_memory_snapshots
                                (tenant_id, context_ref, state_json, revision, updated_at)
                            VALUES (%s, %s, %s::jsonb, 1, now())
                            ON CONFLICT (tenant_id, context_ref) DO UPDATE SET
                                state_json = EXCLUDED.state_json,
                                revision = core_semantic_memory_snapshots.revision + 1,
                                updated_at = now()
                            WHERE core_semantic_memory_snapshots.revision = %s
                            RETURNING revision
                        """, (tenant, scope, payload, expected_revision))
                    row = cursor.fetchone()
                    if row is None:
                        raise RuntimeError("semantic memory revision conflict")
                    return int(row[0])

    def restore(self, memory: CognitiveMemory, *, context: PrincipalContext,
                context_ref: str) -> int:
        tenant, scope = self._scope(context, context_ref)
        if not isinstance(memory, CognitiveMemory):
            raise TypeError("memory must be a CognitiveMemory")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute("""
                        SELECT state_json, revision FROM core_semantic_memory_snapshots
                        WHERE tenant_id = %s AND context_ref = %s
                    """, (tenant, scope))
                    row = cursor.fetchone()
        if row is None:
            return 0
        state = row[0] if isinstance(row[0], dict) else json.loads(row[0])
        if state.get("schema_version") != 1:
            raise ValueError("unsupported semantic memory snapshot schema")
        concepts = tuple(Concept(**item) for item in state.get("concepts", ()))
        relations = tuple(SemanticRelation(**item) for item in state.get("relations", ()))
        evidence = tuple(Evidence(
            evidence_id=item["evidence_id"],
            proposition=Proposition(**item["proposition"]),
            source=item["source"], confidence=item["confidence"],
            observed_at=datetime.fromisoformat(item["observed_at"]),
            supports=item["supports"], provenance=item["provenance"],
        ) for item in state.get("evidence", ()))
        episodes = tuple(Episode(
            event_id=item["event_id"], occurred_at=datetime.fromisoformat(item["occurred_at"]),
            event_type=item["event_type"], subject=item["subject"],
            actors=tuple(item["actors"]), outcome=item["outcome"],
            source=item["source"], provenance=item["provenance"],
            asset_refs=tuple(tuple(ref) for ref in item.get("asset_refs", ())),
        ) for item in state.get("episodes", ()))
        from core24k.memory.semantic import SemanticMemory
        candidate = SemanticMemory()
        for concept in concepts:
            candidate.add_concept(concept)
        candidate.extend_relations(relations)
        for concept in candidate.concepts():
            memory.semantic.add_concept(concept)
        existing_evidence = {item.evidence_id for item in memory.beliefs.all_evidence()}
        memory.beliefs.extend(item for item in evidence if item.evidence_id not in existing_evidence)
        existing_assertions = {item.assertion_id for item in memory.semantic.relations()}
        memory.semantic.extend_relations(
            item for item in candidate.relations()
            if item.assertion_id not in existing_assertions
        )
        existing_episodes = {item.event_id for item in memory.episodic.all()}
        memory.episodic.extend(item for item in episodes if item.event_id not in existing_episodes)
        memory._verified_episode_ids[scope] = set(state.get("verified_episode_ids", ()))
        for item in state.get("decision_forecasts", ()):
            forecast = DecisionForecastRecord(
                forecast_id=item["forecast_id"], context_ref=item["context_ref"],
                candidate_id=item["candidate_id"],
                probabilities=tuple((str(label), float(probability))
                                    for label, probability in item["probabilities"]),
                observed_outcome=item.get("observed_outcome"),
                brier_score=float(item["brier_score"]) if item.get("brier_score") is not None else None,
            )
            if forecast.context_ref != scope:
                raise ValueError("snapshot contains a forecast from another context")
            existing = memory._decision_forecasts.get(forecast.forecast_id)
            if existing is not None and existing != forecast:
                raise ValueError("conflicting decision forecast already exists in memory")
            memory._decision_forecasts[forecast.forecast_id] = forecast
        return int(row[1])
