"""Tenant-scoped durable scheduler ledger for cognitive learning cycles.

The scheduler stores idempotent run identities and fenced leases. It does not
start background threads or invent a training corpus; deployment code decides
when to call run_learning_cycle and supplies an authenticated tenant context.
"""
from __future__ import annotations

import json
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, ContextManager

from core24k.auth.session import PrincipalContext, require_same_tenant

ConnectionFactory = Callable[[], ContextManager[Any]]


@dataclass(frozen=True)
class LearningRunClaim:
    tenant_id: str
    model_id: str
    context_ref: str
    run_id: str
    worker_id: str
    lease_token: str
    attempt: int
    lease_until: datetime


@dataclass(frozen=True)
class LearningRunRecord:
    tenant_id: str
    model_id: str
    context_ref: str
    run_id: str
    status: str
    attempt: int
    worker_id: str | None
    lease_until: datetime | None
    result: dict[str, Any] | None
    error_code: str | None
    created_at: datetime
    updated_at: datetime


class PostgresLearningRunStore:
    """PostgreSQL idempotency, lease ownership, and run-history adapter."""

    def __init__(self, connection_factory: ConnectionFactory) -> None:
        if not callable(connection_factory):
            raise TypeError("connection_factory must be callable")
        self._connection_factory = connection_factory

    @staticmethod
    def _scope(
        context: PrincipalContext, model_id: str, context_ref: str, run_id: str,
    ) -> tuple[str, str, str, str]:
        if not isinstance(context, PrincipalContext):
            raise TypeError("authenticated PrincipalContext is required")
        require_same_tenant(context.tenant.tenant_id, context)
        values = (model_id, context_ref, run_id)
        if any(not isinstance(value, str) or not value.strip() or len(value) > 256 for value in values):
            raise ValueError("model_id, context_ref, and run_id must be bounded non-empty strings")
        tenant_id = context.tenant.tenant_id
        scope = context_ref.strip()
        if scope != tenant_id + ":" + model_id.strip():
            raise PermissionError("learning context_ref must match the authenticated tenant and model")
        return tenant_id, model_id.strip(), scope, run_id.strip()

    @staticmethod
    def _install_tenant(cursor: Any, context: PrincipalContext) -> None:
        cursor.execute(
            "SELECT set_config('app.tenant_id', %s, true)",
            (context.tenant.tenant_id,),
        )

    def claim(
        self, *, context: PrincipalContext, model_id: str, context_ref: str,
        run_id: str, worker_id: str, lease_seconds: int = 300,
    ) -> LearningRunClaim | None:
        tenant, model, scope, identity = self._scope(context, model_id, context_ref, run_id)
        if not isinstance(worker_id, str) or not worker_id.strip() or len(worker_id) > 128:
            raise ValueError("worker_id must be bounded and non-empty")
        if type(lease_seconds) is not int or not 5 <= lease_seconds <= 3600:
            raise ValueError("lease_seconds must be between 5 and 3600")
        token = uuid.uuid4().hex
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        """INSERT INTO core_learning_runs
                           (tenant_id, model_id, context_ref, run_id, status, attempt,
                            created_at, updated_at)
                           VALUES (%s, %s, %s, %s, 'pending', 0, now(), now())
                           ON CONFLICT (tenant_id, model_id, context_ref, run_id) DO NOTHING""",
                        (tenant, model, scope, identity),
                    )
                    cursor.execute(
                        """UPDATE core_learning_runs
                           SET status='running', attempt=attempt+1, worker_id=%s,
                               lease_token=%s, lease_until=now() + (%s * interval '1 second'),
                               updated_at=now(), error_code=NULL
                           WHERE tenant_id=%s AND model_id=%s AND context_ref=%s AND run_id=%s
                             AND (status IN ('pending','retryable')
                                  OR (status='running' AND lease_until < now()))
                           RETURNING attempt, lease_until""",
                        (worker_id.strip(), token, lease_seconds, tenant, model, scope, identity),
                    )
                    row = cursor.fetchone()
                    if row is None:
                        return None
                    return LearningRunClaim(
                        tenant, model, scope, identity, worker_id.strip(),
                        token, int(row[0]), row[1],
                    )

    def heartbeat(
        self, claim: LearningRunClaim, *, context: PrincipalContext,
        lease_seconds: int = 300,
    ) -> datetime:
        self._validate_claim(claim, context)
        if type(lease_seconds) is not int or not 5 <= lease_seconds <= 3600:
            raise ValueError("lease_seconds must be between 5 and 3600")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        """UPDATE core_learning_runs
                           SET lease_until=now() + (%s * interval '1 second'), updated_at=now()
                           WHERE tenant_id=%s AND model_id=%s AND context_ref=%s AND run_id=%s
                             AND status='running' AND worker_id=%s AND lease_token=%s
                             AND attempt=%s AND lease_until > now()
                           RETURNING lease_until""",
                        (lease_seconds, claim.tenant_id, claim.model_id, claim.context_ref,
                         claim.run_id, claim.worker_id, claim.lease_token, claim.attempt),
                    )
                    row = cursor.fetchone()
                    if row is None:
                        raise RuntimeError("learning run lease lost or expired")
                    return row[0]

    @staticmethod
    def _validate_claim(claim: LearningRunClaim, context: PrincipalContext) -> None:
        if not isinstance(claim, LearningRunClaim):
            raise TypeError("claim must be a LearningRunClaim")
        require_same_tenant(claim.tenant_id, context)
        if claim.tenant_id != context.tenant.tenant_id:
            raise PermissionError("learning run claim belongs to another tenant")

    def finish(
        self, claim: LearningRunClaim, *, context: PrincipalContext,
        result: dict[str, Any],
    ) -> None:
        self._terminal(claim, context=context, status="succeeded", result=result, error_code=None)

    def fail(
        self, claim: LearningRunClaim, *, context: PrincipalContext,
        error_code: str, retryable: bool = True,
    ) -> None:
        if not isinstance(error_code, str) or not error_code.strip() or len(error_code) > 64:
            raise ValueError("error_code must be bounded and non-empty")
        if type(retryable) is not bool:
            raise TypeError("retryable must be boolean")
        self._terminal(
            claim, context=context, status="retryable" if retryable else "failed",
            result=None, error_code=error_code.strip(),
        )

    def _terminal(
        self, claim: LearningRunClaim, *, context: PrincipalContext,
        status: str, result: dict[str, Any] | None, error_code: str | None,
    ) -> None:
        self._validate_claim(claim, context)
        if result is not None:
            try:
                encoded = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("learning run result must be finite JSON data") from exc
            if len(encoded.encode("utf-8")) > 128 * 1024:
                raise ValueError("learning run result exceeds 128 KiB")
        else:
            encoded = None
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        """UPDATE core_learning_runs
                           SET status=%s, result_json=%s::jsonb, error_code=%s,
                               worker_id=NULL, lease_token=NULL, lease_until=NULL, updated_at=now()
                           WHERE tenant_id=%s AND model_id=%s AND context_ref=%s AND run_id=%s
                             AND status='running' AND worker_id=%s AND lease_token=%s
                             AND attempt=%s AND lease_until > now()""",
                        (status, encoded, error_code, claim.tenant_id, claim.model_id,
                         claim.context_ref, claim.run_id, claim.worker_id,
                         claim.lease_token, claim.attempt),
                    )
                    if cursor.rowcount != 1:
                        raise RuntimeError("learning run lease lost; stale worker cannot commit")

    def history(
        self, *, context: PrincipalContext, model_id: str,
        context_ref: str, limit: int = 50,
    ) -> tuple[LearningRunRecord, ...]:
        """List bounded run history for exactly one authenticated tenant/model scope."""
        tenant, model, scope, _ = self._scope(
            context, model_id, context_ref, "_history_query_",
        )
        if type(limit) is not int or not 1 <= limit <= 200:
            raise ValueError("history limit must be between 1 and 200")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        """SELECT run_id, status, attempt, worker_id, lease_until,
                                  result_json, error_code, created_at, updated_at
                           FROM core_learning_runs
                           WHERE tenant_id=%s AND model_id=%s AND context_ref=%s
                           ORDER BY created_at DESC, run_id DESC LIMIT %s""",
                        (tenant, model, scope, limit),
                    )
                    rows = cursor.fetchall()
        records = []
        for row in rows:
            payload = row[5] if isinstance(row[5], dict) or row[5] is None else json.loads(row[5])
            records.append(LearningRunRecord(
                tenant, model, scope, str(row[0]), str(row[1]), int(row[2]),
                row[3], row[4], payload, row[6], row[7], row[8],
            ))
        return tuple(records)

    def get(
        self, *, context: PrincipalContext, model_id: str,
        context_ref: str, run_id: str,
    ) -> LearningRunRecord | None:
        tenant, model, scope, identity = self._scope(context, model_id, context_ref, run_id)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        """SELECT status, attempt, worker_id, lease_until, result_json,
                                  error_code, created_at, updated_at
                           FROM core_learning_runs
                           WHERE tenant_id=%s AND model_id=%s AND context_ref=%s AND run_id=%s""",
                        (tenant, model, scope, identity),
                    )
                    row = cursor.fetchone()
        if row is None:
            return None
        payload = row[4] if isinstance(row[4], dict) or row[4] is None else json.loads(row[4])
        return LearningRunRecord(
            tenant, model, scope, identity, str(row[0]), int(row[1]),
            row[2], row[3], payload, row[5], row[6], row[7],
        )


def run_learning_cycle_once(
    store: PostgresLearningRunStore, system: Any, *,
    context: PrincipalContext, context_ref: str, run_id: str, worker_id: str,
    lease_seconds: int = 300, observation_limit: int = 16,
    min_support: int = 3, min_sources: int = 2,
) -> LearningRunRecord | None:
    """Claim and execute one idempotent learning cycle.

    Returns the persisted record, or None when another worker owns the live
    lease / the same run is already terminal. Training is intentionally not
    exposed here: training needs an explicit separately reviewed corpus and
    train split, and must not be smuggled into a periodic scheduler.
    """
    if not callable(getattr(system, "run_learning_cycle", None)):
        raise TypeError("system must expose run_learning_cycle()")
    model_id = getattr(system, "model_id", None)
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("system must expose a non-empty model_id")
    claim = store.claim(
        context=context, model_id=model_id, context_ref=context_ref,
        run_id=run_id, worker_id=worker_id, lease_seconds=lease_seconds,
    )
    if claim is None:
        return store.get(
            context=context, model_id=model_id, context_ref=context_ref,
            run_id=run_id,
        )
    stop_heartbeat = threading.Event()
    lease_lost = threading.Event()

    def renew_lease() -> None:
        interval = max(1.0, lease_seconds / 3.0)
        while not stop_heartbeat.wait(interval):
            try:
                store.heartbeat(claim, context=context, lease_seconds=lease_seconds)
            except Exception:
                # Fail closed: a worker that cannot prove lease ownership may
                # finish computation, but cannot commit a result.
                lease_lost.set()
                return

    heartbeat_thread = threading.Thread(
        target=renew_lease, name="24k-learning-lease", daemon=True,
    )
    heartbeat_thread.start()
    try:
        result = system.run_learning_cycle(
            context=context, context_ref=context_ref, worker_id=worker_id,
            observation_limit=observation_limit, lease_seconds=min(lease_seconds, 3600),
            min_support=min_support, min_sources=min_sources,
        )
        reconciliation = dict(result.reconciliation)
        summary = {
            "reconciliation": {
                key: int(reconciliation.get(key, 0))
                for key in ("claimed", "processed", "retried", "dead")
            },
            "consolidation_revision": (
                int(result.consolidation["revision"])
                if isinstance(result.consolidation, dict)
                and "revision" in result.consolidation else None
            ),
            "training_requested": result.release is not None,
            "promoted": bool(result.release.promoted) if result.release is not None else False,
        }
        stop_heartbeat.set()
        heartbeat_thread.join(timeout=max(2.0, lease_seconds / 3.0 + 1.0))
        if heartbeat_thread.is_alive() or lease_lost.is_set():
            raise RuntimeError("learning run lease renewal failed; result was not committed")
        store.finish(claim, context=context, result=summary)
    except Exception as exc:
        stop_heartbeat.set()
        heartbeat_thread.join(timeout=2.0)
        # Never persist exception text, prompts, or source payloads in the run ledger.
        try:
            store.fail(
                claim, context=context, error_code="learning_cycle_failed",
                retryable=not isinstance(exc, (PermissionError, ValueError, TypeError)),
            )
        except Exception:
            # Lease loss or a database fault must not allow a stale worker to
            # overwrite another owner's state or mask the original exception.
            pass
        raise
    return store.get(
        context=context, model_id=model_id, context_ref=context_ref,
        run_id=run_id,
    )
