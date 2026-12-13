"""PostgreSQL job queue with tenant RLS and SKIP LOCKED worker claims."""
from __future__ import annotations

import json
from datetime import datetime, timezone
import math
import re
from typing import Any, Callable, ContextManager
from uuid import uuid4

from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.jobs.engine import (
    GenerationJob, GenerationJobRepository, JobConflict, JobEvent, JobNotFound,
    JobOperation, JobStatus, IdempotencyConflict, LeaseLost,
)

ConnectionFactory = Callable[[], ContextManager[Any]]
_COLUMNS = """job_id, tenant_id, owner_subject, profile_id, operation, request_payload,
request_hash, idempotency_key, status, attempt_count, max_attempts, created_at,
updated_at, available_at, lease_owner, lease_token, lease_expires_at,
cancel_requested, error_code, result_ref, finished_at"""


def _epoch(value: Any) -> float | None:
    return value.timestamp() if value is not None else None


def _job(row: Any) -> GenerationJob:
    return GenerationJob(
        job_id=str(row[0]), tenant_id=str(row[1]), owner_subject=str(row[2]),
        profile_id=str(row[3]) if row[3] is not None else None,
        operation=JobOperation(str(row[4])),
        payload=row[5] if isinstance(row[5], dict) else json.loads(row[5]),
        request_hash=str(row[6]), idempotency_key=str(row[7]), status=JobStatus(str(row[8])),
        attempt_count=int(row[9]), max_attempts=int(row[10]),
        created_at=_epoch(row[11]) or 0, updated_at=_epoch(row[12]) or 0,
        available_at=_epoch(row[13]) or 0, lease_owner=row[14],
        lease_token=str(row[15]) if row[15] is not None else None,
        lease_expires_at=_epoch(row[16]), cancel_requested=bool(row[17]),
        error_code=row[18], result_ref=row[19], finished_at=_epoch(row[20]),
    )


def _dt(value: float) -> datetime:
    return datetime.fromtimestamp(value, tz=timezone.utc)


class PostgresGenerationJobRepository(GenerationJobRepository):
    """Durable repository. The supplied DB role must be tenant-RLS constrained."""

    def __init__(self, connection_factory: ConnectionFactory) -> None:
        self._connection_factory = connection_factory

    @staticmethod
    def _tenant(cursor: Any, context: PrincipalContext) -> None:
        cursor.execute("SELECT set_config('app.tenant_id', %s, true)", (context.tenant.tenant_id,))

    @staticmethod
    def _event(
        cursor: Any, job: GenerationJob, actor: str, event_type: str,
        old: JobStatus | None, new: JobStatus, now: float, reason: str | None = None,
    ) -> None:
        cursor.execute(
            """INSERT INTO core_generation_job_events
            (event_id, job_id, tenant_id, sequence, actor_subject, event_type,
             from_status, to_status, reason_code, created_at)
            VALUES (gen_random_uuid(), %s, %s,
              COALESCE((SELECT MAX(sequence) + 1 FROM core_generation_job_events
                        WHERE tenant_id = %s AND job_id = %s), 1),
              %s, %s, %s, %s, %s, %s)""",
            (job.job_id, job.tenant_id, job.tenant_id, job.job_id, actor, event_type,
             old.value if old else None, new.value, reason, _dt(now)),
        )

    def create(self, job: GenerationJob, context: PrincipalContext) -> GenerationJob:
        require_same_tenant(job.tenant_id, context)
        if job.owner_subject != context.principal.user_id:
            raise JobNotFound("job owner must match authenticated account")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._tenant(cursor, context)
                    cursor.execute(
                        f"""INSERT INTO core_generation_jobs
                        (job_id, tenant_id, owner_subject, profile_id, operation, request_payload,
                         request_hash, idempotency_key, status, attempt_count, max_attempts,
                         created_at, updated_at, available_at)
                        VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s, 'queued', 0, %s, %s, %s, %s)
                        ON CONFLICT (tenant_id, owner_subject, idempotency_key) DO NOTHING
                        RETURNING {_COLUMNS}""",
                        (job.job_id, job.tenant_id, job.owner_subject, job.profile_id,
                         job.operation.value, json.dumps(dict(job.payload)), job.request_hash,
                         job.idempotency_key, job.max_attempts, _dt(job.created_at),
                         _dt(job.updated_at), _dt(job.available_at)),
                    )
                    row = cursor.fetchone()
                    if row is not None:
                        created = _job(row)
                        self._event(cursor, created, context.principal.user_id, "job.queued", None, JobStatus.QUEUED, job.created_at)
                        # Job and notification are committed atomically in this transaction.
                        cursor.execute(
                            """INSERT INTO core_outbox
                            (outbox_id, tenant_id, aggregate_type, aggregate_id, event_type, event_payload, created_at, available_at)
                            VALUES (%s, %s, 'generation_job', %s, 'generation_job.queued',
                                    %s::jsonb, %s, %s)""",
                            (str(uuid4()), created.tenant_id, created.job_id,
                             json.dumps({"job_id": created.job_id, "operation": created.operation.value}),
                             _dt(job.created_at), _dt(job.created_at)),
                        )
                        return created
                    cursor.execute(
                        f"""SELECT {_COLUMNS} FROM core_generation_jobs
                        WHERE owner_subject = %s AND idempotency_key = %s""",
                        (job.owner_subject, job.idempotency_key),
                    )
                    existing_row = cursor.fetchone()
                    if existing_row is None:
                        raise JobConflict("idempotency conflict could not be resolved")
                    existing = _job(existing_row)
                    if existing.request_hash != job.request_hash:
                        raise IdempotencyConflict("idempotency key belongs to a different request")
                    return existing

    def get(self, job_id: str, context: PrincipalContext) -> GenerationJob:
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._tenant(cursor, context)
                    cursor.execute(
                        f"SELECT {_COLUMNS} FROM core_generation_jobs WHERE job_id = %s AND owner_subject = %s",
                        (job_id, context.principal.user_id),
                    )
                    row = cursor.fetchone()
                    if row is None:
                        raise JobNotFound("job is private or unavailable")
                    return _job(row)

    def list_for(self, context: PrincipalContext, limit: int = 50) -> tuple[GenerationJob, ...]:
        if not 1 <= limit <= 200:
            raise ValueError("limit must be between 1 and 200")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._tenant(cursor, context)
                    cursor.execute(
                        f"SELECT {_COLUMNS} FROM core_generation_jobs WHERE owner_subject = %s ORDER BY created_at DESC LIMIT %s",
                        (context.principal.user_id, limit),
                    )
                    return tuple(_job(row) for row in cursor.fetchall())

    def claim_next(
        self, context: PrincipalContext, worker_id: str, now: float, lease_seconds: int,
        job_id: str | None = None,
    ) -> GenerationJob | None:
        if not worker_id.strip() or not 1 <= lease_seconds <= 3600:
            raise ValueError("worker_id and a lease between 1 and 3600 seconds are required")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._tenant(cursor, context)
                    cursor.execute(
                        f"""SELECT {_COLUMNS} FROM core_generation_jobs
                        WHERE status = 'running' AND lease_expires_at <= %s
                        ORDER BY lease_expires_at FOR UPDATE SKIP LOCKED""",
                        (_dt(now),),
                    )
                    for row in cursor.fetchall():
                        expired = _job(row)
                        new_status = (JobStatus.CANCELLED if expired.cancel_requested else
                                      JobStatus.QUEUED if expired.attempt_count < expired.max_attempts else JobStatus.FAILED)
                        cursor.execute(
                            """UPDATE core_generation_jobs SET status = %s, lease_owner = NULL,
                            lease_token = NULL, lease_expires_at = NULL, error_code = 'lease_expired',
                            available_at = %s, updated_at = %s, finished_at = %s WHERE job_id = %s""",
                            (new_status.value, _dt(now), _dt(now), _dt(now) if new_status in (JobStatus.FAILED, JobStatus.CANCELLED) else None, expired.job_id),
                        )
                        self._event(cursor, expired, context.principal.user_id, "job.lease_expired", JobStatus.RUNNING, new_status, now, "lease_expired")
                    target_clause = " AND job_id = %s AND owner_subject = %s" if job_id is not None else ""
                    target_params = (job_id, context.principal.user_id) if job_id is not None else ()
                    cursor.execute(
                        f"""SELECT {_COLUMNS} FROM core_generation_jobs
                        WHERE status = 'queued' AND cancel_requested = FALSE AND available_at <= %s
                        {target_clause}
                        ORDER BY available_at, created_at LIMIT 1 FOR UPDATE SKIP LOCKED""",
                        (_dt(now), *target_params),
                    )
                    row = cursor.fetchone()
                    if row is None:
                        return None
                    job = _job(row)
                    token = str(uuid4())
                    cursor.execute(
                        f"""UPDATE core_generation_jobs SET status = 'running',
                        attempt_count = attempt_count + 1, lease_owner = %s, lease_token = %s,
                        lease_expires_at = %s, updated_at = %s
                        WHERE job_id = %s RETURNING {_COLUMNS}""",
                        (worker_id, token, _dt(now + lease_seconds), _dt(now), job.job_id),
                    )
                    claimed = _job(cursor.fetchone())
                    self._event(cursor, claimed, context.principal.user_id, "job.claimed", JobStatus.QUEUED, JobStatus.RUNNING, now)
                    return claimed

    def _leased(self, cursor: Any, job_id: str, token: str, context: PrincipalContext, now: float) -> GenerationJob:
        self._tenant(cursor, context)
        cursor.execute(
            f"""SELECT {_COLUMNS} FROM core_generation_jobs
            WHERE job_id = %s AND owner_subject = %s AND status = 'running'
            AND lease_token = %s AND lease_expires_at > %s FOR UPDATE""",
            (job_id, context.principal.user_id, token, _dt(now)),
        )
        row = cursor.fetchone()
        if row is None:
            raise LeaseLost("worker lease is missing, expired, or belongs to another worker")
        return _job(row)

    def heartbeat(self, job_id: str, lease_token: str, context: PrincipalContext, now: float, lease_seconds: int) -> GenerationJob:
        if not 1 <= lease_seconds <= 3600:
            raise ValueError("lease_seconds must be between 1 and 3600")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    job = self._leased(cursor, job_id, lease_token, context, now)
                    if job.cancel_requested:
                        raise JobConflict("cancellation has been requested")
                    cursor.execute(
                        f"UPDATE core_generation_jobs SET lease_expires_at = %s, updated_at = %s WHERE job_id = %s RETURNING {_COLUMNS}",
                        (_dt(now + lease_seconds), _dt(now), job_id),
                    )
                    return _job(cursor.fetchone())

    def complete(self, job_id: str, lease_token: str, context: PrincipalContext, now: float, result_ref: str) -> GenerationJob:
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", result_ref):
            raise ValueError("result_ref must be an opaque private asset identifier, not a URL")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    job = self._leased(cursor, job_id, lease_token, context, now)
                    if job.cancel_requested:
                        raise JobConflict("cancellation has been requested")
                    cursor.execute(
                        f"""UPDATE core_generation_jobs SET status = 'succeeded', result_ref = %s,
                        finished_at = %s, updated_at = %s, lease_owner = NULL, lease_token = NULL,
                        lease_expires_at = NULL WHERE job_id = %s RETURNING {_COLUMNS}""",
                        (result_ref, _dt(now), _dt(now), job_id),
                    )
                    updated = _job(cursor.fetchone())
                    self._event(cursor, updated, job.lease_owner or job.owner_subject, "job.succeeded", JobStatus.RUNNING, JobStatus.SUCCEEDED, now)
                    return updated

    def fail(self, job_id: str, lease_token: str, context: PrincipalContext, now: float, error_code: str, retry_delay: float, retryable: bool = True) -> GenerationJob:
        if not error_code or len(error_code) > 96 or retry_delay < 0 or retry_delay > 86400 or not math.isfinite(retry_delay):
            raise ValueError("a bounded error code and retry delay between 0 and 86400 seconds are required")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    job = self._leased(cursor, job_id, lease_token, context, now)
                    status = JobStatus.QUEUED if retryable and job.attempt_count < job.max_attempts else JobStatus.FAILED
                    cursor.execute(
                        f"""UPDATE core_generation_jobs SET status = %s, error_code = %s,
                        available_at = %s, finished_at = %s, updated_at = %s, lease_owner = NULL,
                        lease_token = NULL, lease_expires_at = NULL WHERE job_id = %s
                        RETURNING {_COLUMNS}""",
                        (status.value, error_code, _dt(now + retry_delay if status is JobStatus.QUEUED else now),
                         _dt(now) if status is JobStatus.FAILED else None, _dt(now), job_id),
                    )
                    updated = _job(cursor.fetchone())
                    event_type = "job.retry_scheduled" if status is JobStatus.QUEUED else "job.failed"
                    self._event(cursor, updated, job.lease_owner or job.owner_subject, event_type, JobStatus.RUNNING, status, now, error_code)
                    return updated

    def cancel(self, job_id: str, context: PrincipalContext, now: float) -> GenerationJob:
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._tenant(cursor, context)
                    cursor.execute(
                        f"SELECT {_COLUMNS} FROM core_generation_jobs WHERE job_id = %s AND owner_subject = %s FOR UPDATE",
                        (job_id, context.principal.user_id),
                    )
                    row = cursor.fetchone()
                    if row is None:
                        raise JobNotFound("job is private or unavailable")
                    job = _job(row)
                    if job.status in (JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED):
                        return job
                    if job.status is JobStatus.QUEUED:
                        cursor.execute(
                            f"""UPDATE core_generation_jobs SET status = 'cancelled',
                            finished_at = %s, updated_at = %s WHERE job_id = %s RETURNING {_COLUMNS}""",
                            (_dt(now), _dt(now), job_id),
                        )
                        updated = _job(cursor.fetchone())
                        self._event(cursor, updated, context.principal.user_id, "job.cancelled", JobStatus.QUEUED, JobStatus.CANCELLED, now)
                    else:
                        cursor.execute(
                            f"UPDATE core_generation_jobs SET cancel_requested = TRUE, updated_at = %s WHERE job_id = %s RETURNING {_COLUMNS}",
                            (_dt(now), job_id),
                        )
                        updated = _job(cursor.fetchone())
                        self._event(cursor, updated, context.principal.user_id, "job.cancel_requested", JobStatus.RUNNING, JobStatus.RUNNING, now)
                    return updated

    def acknowledge_cancel(self, job_id: str, lease_token: str, context: PrincipalContext, now: float) -> GenerationJob:
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    job = self._leased(cursor, job_id, lease_token, context, now)
                    if not job.cancel_requested:
                        raise JobConflict("cancellation was not requested")
                    cursor.execute(
                        f"""UPDATE core_generation_jobs SET status = 'cancelled', finished_at = %s,
                        updated_at = %s, lease_owner = NULL, lease_token = NULL, lease_expires_at = NULL
                        WHERE job_id = %s RETURNING {_COLUMNS}""",
                        (_dt(now), _dt(now), job_id),
                    )
                    updated = _job(cursor.fetchone())
                    self._event(cursor, updated, job.lease_owner or job.owner_subject, "job.cancelled", JobStatus.RUNNING, JobStatus.CANCELLED, now)
                    return updated

    def events_for(self, job_id: str, context: PrincipalContext) -> tuple[JobEvent, ...]:
        self.get(job_id, context)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._tenant(cursor, context)
                    cursor.execute(
                        """SELECT event_id, job_id, tenant_id, sequence, actor_subject,
                        event_type, from_status, to_status, reason_code, created_at
                        FROM core_generation_job_events WHERE job_id = %s ORDER BY sequence""",
                        (job_id,),
                    )
                    return tuple(JobEvent(
                        event_id=str(r[0]), job_id=str(r[1]), tenant_id=str(r[2]),
                        sequence=int(r[3]), actor_subject=str(r[4]), event_type=str(r[5]),
                        from_status=r[6], to_status=str(r[7]), reason_code=r[8],
                        created_at=_epoch(r[9]) or 0,
                    ) for r in cursor.fetchall())
