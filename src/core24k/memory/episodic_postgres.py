"""Tenant-scoped append-only PostgreSQL storage for verified episodic memory."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Any, Callable, ContextManager

from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.memory.episodic import Episode

ConnectionFactory = Callable[[], ContextManager[Any]]


class PostgresEpisodicMemoryStore:
    """Persist verified episodes by tenant and exact cognitive context."""

    def __init__(self, connection_factory: ConnectionFactory) -> None:
        if not callable(connection_factory):
            raise TypeError("connection_factory must be callable")
        self._connection_factory = connection_factory

    @staticmethod
    def _scope(context: PrincipalContext, context_ref: str) -> tuple[str, str]:
        if not isinstance(context, PrincipalContext):
            raise TypeError("authenticated PrincipalContext is required")
        require_same_tenant(context.tenant.tenant_id, context)
        if not isinstance(context_ref, str) or not context_ref.strip() or len(context_ref) > 256:
            raise ValueError("context_ref must be bounded and non-empty")
        tenant_id = context.tenant.tenant_id
        scope = context_ref.strip()
        if not scope.startswith(tenant_id + ":") or not scope[len(tenant_id) + 1:]:
            raise PermissionError("context_ref must be bound to the authenticated tenant")
        return tenant_id, scope

    @staticmethod
    def _install_tenant(cursor: Any, context: PrincipalContext) -> None:
        cursor.execute(
            "SELECT set_config('app.tenant_id', %s, true)",
            (context.tenant.tenant_id,),
        )

    @staticmethod
    def _encode(episode: Episode) -> tuple[str, str]:
        if not isinstance(episode, Episode):
            raise TypeError("episode must be an Episode")
        payload = json.dumps({
            "event_id": episode.event_id,
            "occurred_at": episode.occurred_at.isoformat(),
            "event_type": episode.event_type,
            "subject": episode.subject,
            "actors": list(episode.actors),
            "outcome": episode.outcome,
            "source": episode.source,
            "provenance": episode.provenance,
            "asset_refs": [list(item) for item in episode.asset_refs],
        }, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        return payload, hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def _decode(payload: Any) -> Episode:
        state = payload if isinstance(payload, dict) else json.loads(payload)
        return Episode(
            event_id=state["event_id"],
            occurred_at=datetime.fromisoformat(state["occurred_at"]),
            event_type=state["event_type"],
            subject=state["subject"],
            actors=tuple(state["actors"]),
            outcome=state["outcome"],
            source=state["source"],
            provenance=state["provenance"],
            asset_refs=tuple(tuple(item) for item in state.get("asset_refs", ())),
        )

    def append(
        self, episode: Episode, *, context: PrincipalContext, context_ref: str,
    ) -> None:
        tenant, scope = self._scope(context, context_ref)
        payload, digest = self._encode(episode)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        """INSERT INTO core_verified_episodes
                           (tenant_id, context_ref, event_id, payload_json, payload_sha256, created_at)
                           VALUES (%s, %s, %s, %s::jsonb, %s, now())
                           ON CONFLICT (tenant_id, context_ref, event_id) DO NOTHING""",
                        (tenant, scope, episode.event_id, payload, digest),
                    )
                    if cursor.rowcount == 1:
                        return
                    cursor.execute(
                        """SELECT payload_sha256 FROM core_verified_episodes
                           WHERE tenant_id=%s AND context_ref=%s AND event_id=%s""",
                        (tenant, scope, episode.event_id),
                    )
                    row = cursor.fetchone()
                    if row is None or str(row[0]).strip() != digest:
                        raise ValueError("verified episode ID already exists with a different immutable payload")

    def load(
        self, *, context: PrincipalContext, context_ref: str,
        limit: int = 10000,
    ) -> tuple[Episode, ...]:
        tenant, scope = self._scope(context, context_ref)
        if type(limit) is not int or not 1 <= limit <= 100000:
            raise ValueError("limit must be between 1 and 100000")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        """SELECT event_id, payload_json, payload_sha256
                           FROM core_verified_episodes
                           WHERE tenant_id=%s AND context_ref=%s
                           ORDER BY created_at, event_id LIMIT %s""",
                        (tenant, scope, limit),
                    )
                    rows = cursor.fetchall()
        episodes = []
        for event_id, payload, digest in rows:
            episode = self._decode(payload)
            _, actual = self._encode(episode)
            if episode.event_id != event_id or actual != str(digest).strip():
                raise ValueError("stored verified episode digest or identity mismatch")
            episodes.append(episode)
        return tuple(episodes)
