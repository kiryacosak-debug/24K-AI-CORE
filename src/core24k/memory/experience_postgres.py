"""Tenant-scoped append-only PostgreSQL persistence for consolidated experience."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, ContextManager

from core24k.auth.session import PrincipalContext, require_same_tenant
from .experience_consolidation import (
    ConsolidatedExperience, ConsolidatedOutcome, ExperienceConsolidation,
)

ConnectionFactory = Callable[[], ContextManager[Any]]


@dataclass(frozen=True)
class PersistedExperienceConsolidation:
    revision: int
    digest: str
    created_at: datetime
    consolidation: ExperienceConsolidation


class PostgresExperienceConsolidationStore:
    """Immutable, tenant/context-isolated consolidation snapshots."""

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
        cursor.execute(
            "SELECT set_config('app.tenant_id', %s, true)",
            (context.tenant.tenant_id,),
        )

    @staticmethod
    def _encode(value: ExperienceConsolidation) -> tuple[str, str]:
        if not isinstance(value, ExperienceConsolidation):
            raise TypeError("consolidation must be an ExperienceConsolidation")
        if any(item.context_ref != value.context_ref for item in value.experiences):
            raise ValueError("all consolidated experiences must match the snapshot context")
        payload_obj = {
            "schema_version": 1,
            "context_ref": value.context_ref,
            "verified_episode_count": value.verified_episode_count,
            "recurring_experience_count": value.recurring_experience_count,
            "contested_family_count": value.contested_family_count,
            "experiences": [{
                "context_ref": item.context_ref,
                "subject": item.subject,
                "event_type": item.event_type,
                "actors": list(item.actors),
                "status": item.status,
                "summary": item.summary,
                "outcomes": [{
                    "outcome": outcome.outcome,
                    "episode_count": outcome.episode_count,
                    "distinct_sources": list(outcome.distinct_sources),
                    "episode_ids": list(outcome.episode_ids),
                    "first_seen": outcome.first_seen.isoformat(),
                    "last_seen": outcome.last_seen.isoformat(),
                    "status": outcome.status,
                } for outcome in item.outcomes],
            } for item in value.experiences],
        }
        payload = json.dumps(
            payload_obj, sort_keys=True, separators=(",", ":"), allow_nan=False,
        )
        return payload, hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def _decode(payload: Any) -> ExperienceConsolidation:
        state = payload if isinstance(payload, dict) else json.loads(payload)
        if not isinstance(state, dict) or state.get("schema_version") != 1:
            raise ValueError("unsupported experience consolidation snapshot schema")
        experiences = []
        for item in state.get("experiences", ()):
            if item.get("context_ref") != state.get("context_ref"):
                raise ValueError("snapshot contains an experience from another context")
            outcomes = tuple(ConsolidatedOutcome(
                outcome=outcome["outcome"],
                episode_count=int(outcome["episode_count"]),
                distinct_sources=tuple(outcome["distinct_sources"]),
                episode_ids=tuple(outcome["episode_ids"]),
                first_seen=datetime.fromisoformat(outcome["first_seen"]),
                last_seen=datetime.fromisoformat(outcome["last_seen"]),
                status=outcome["status"],
            ) for outcome in item.get("outcomes", ()))
            experiences.append(ConsolidatedExperience(
                context_ref=item["context_ref"],
                subject=item["subject"],
                event_type=item["event_type"],
                actors=tuple(item["actors"]),
                outcomes=outcomes,
                status=item["status"],
                summary=item["summary"],
            ))
        return ExperienceConsolidation(
            context_ref=state["context_ref"],
            verified_episode_count=int(state["verified_episode_count"]),
            recurring_experience_count=int(state["recurring_experience_count"]),
            contested_family_count=int(state["contested_family_count"]),
            experiences=tuple(experiences),
        )

    def save(
        self, consolidation: ExperienceConsolidation, *,
        context: PrincipalContext, expected_revision: int | None = None,
    ) -> int:
        payload, digest = self._encode(consolidation)
        tenant, scope = self._scope(context, consolidation.context_ref)
        if type(expected_revision) is not int and expected_revision is not None:
            raise ValueError("expected_revision must be a non-negative integer")
        if expected_revision is not None and expected_revision < 0:
            raise ValueError("expected_revision must be a non-negative integer")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                        (tenant + ":" + scope,),
                    )
                    cursor.execute(
                        """SELECT revision FROM core_experience_consolidation_snapshots
                           WHERE tenant_id = %s AND context_ref = %s
                           ORDER BY revision DESC LIMIT 1""",
                        (tenant, scope),
                    )
                    row = cursor.fetchone()
                    current = int(row[0]) if row else 0
                    if expected_revision is not None and current != expected_revision:
                        raise RuntimeError(
                            "experience consolidation revision conflict; reload before writing"
                        )
                    revision = current + 1
                    cursor.execute(
                        """INSERT INTO core_experience_consolidation_snapshots
                           (tenant_id, context_ref, revision, state_json, content_sha256, created_at)
                           VALUES (%s, %s, %s, %s::jsonb, %s, now())""",
                        (tenant, scope, revision, payload, digest),
                    )
                    return revision

    def load(
        self, *, context: PrincipalContext, context_ref: str,
    ) -> PersistedExperienceConsolidation | None:
        tenant, scope = self._scope(context, context_ref)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        """SELECT revision, state_json, content_sha256, created_at
                           FROM core_experience_consolidation_snapshots
                           WHERE tenant_id = %s AND context_ref = %s
                           ORDER BY revision DESC LIMIT 1""",
                        (tenant, scope),
                    )
                    row = cursor.fetchone()
        if row is None:
            return None
        consolidation = self._decode(row[1])
        if consolidation.context_ref != scope:
            raise ValueError("stored consolidation context does not match requested scope")
        _, actual_digest = self._encode(consolidation)
        if actual_digest != str(row[2]).strip():
            raise ValueError("stored experience consolidation digest mismatch")
        return PersistedExperienceConsolidation(
            revision=int(row[0]), consolidation=consolidation,
            digest=str(row[2]), created_at=row[3],
        )

    def history(
        self, *, context: PrincipalContext, context_ref: str,
        limit: int = 50,
    ) -> tuple[PersistedExperienceConsolidation, ...]:
        tenant, scope = self._scope(context, context_ref)
        if type(limit) is not int or not 1 <= limit <= 500:
            raise ValueError("limit must be an integer between 1 and 500")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        """SELECT revision, state_json, content_sha256, created_at
                           FROM core_experience_consolidation_snapshots
                           WHERE tenant_id = %s AND context_ref = %s
                           ORDER BY revision DESC LIMIT %s""",
                        (tenant, scope, limit),
                    )
                    rows = cursor.fetchall()
        history = []
        for row in reversed(rows):
            consolidation = self._decode(row[1])
            if consolidation.context_ref != scope:
                raise ValueError("stored consolidation context does not match requested scope")
            _, actual_digest = self._encode(consolidation)
            if actual_digest != str(row[2]).strip():
                raise ValueError("stored experience consolidation digest mismatch")
            history.append(PersistedExperienceConsolidation(
                revision=int(row[0]), consolidation=consolidation,
                digest=str(row[2]), created_at=row[3],
            ))
        return tuple(history)
