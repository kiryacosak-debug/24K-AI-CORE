"""Zero-dependency durable SQLite job repository.

Uses WAL and BEGIN IMMEDIATE so multiple local worker processes cannot claim
the same job. For production multi-host deployments use the PostgreSQL adapter.
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator
from uuid import uuid4

from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.jobs.engine import (
    GenerationJob, GenerationJobRepository, JobConflict, JobEvent, JobNotFound,
    JobOperation, JobStatus, IdempotencyConflict, LeaseLost,
)

_COLUMNS = """job_id, tenant_id, owner_subject, profile_id, operation, payload,
request_hash, idempotency_key, status, attempt_count, max_attempts, created_at,
updated_at, available_at, lease_owner, lease_token, lease_expires_at,
cancel_requested, error_code, result_ref, finished_at"""


def _job(row: sqlite3.Row) -> GenerationJob:
    return GenerationJob(
        job_id=row["job_id"], tenant_id=row["tenant_id"], owner_subject=row["owner_subject"],
        profile_id=row["profile_id"], operation=JobOperation(row["operation"]),
        payload=json.loads(row["payload"]), request_hash=row["request_hash"],
        idempotency_key=row["idempotency_key"], status=JobStatus(row["status"]),
        attempt_count=row["attempt_count"], max_attempts=row["max_attempts"],
        created_at=row["created_at"], updated_at=row["updated_at"],
        available_at=row["available_at"], lease_owner=row["lease_owner"],
        lease_token=row["lease_token"], lease_expires_at=row["lease_expires_at"],
        cancel_requested=bool(row["cancel_requested"]), error_code=row["error_code"],
        result_ref=row["result_ref"], finished_at=row["finished_at"],
    )


class SQLiteGenerationJobRepository(GenerationJobRepository):
    """Durable local queue; safe for multiple processes on one shared filesystem."""

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = str(Path(database_path).expanduser())
        if self.database_path == ":memory:":
            raise ValueError("SQLite job storage requires a durable file path")
        if self.database_path != ":memory:":
            Path(self.database_path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            yield connection
        finally:
            connection.close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS generation_jobs (
                    job_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    owner_subject TEXT NOT NULL,
                    profile_id TEXT,
                    operation TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    request_hash TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attempt_count INTEGER NOT NULL,
                    max_attempts INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    available_at REAL NOT NULL,
                    lease_owner TEXT,
                    lease_token TEXT,
                    lease_expires_at REAL,
                    cancel_requested INTEGER NOT NULL DEFAULT 0,
                    error_code TEXT,
                    result_ref TEXT,
                    finished_at REAL,
                    UNIQUE(tenant_id, owner_subject, idempotency_key)
                );
                CREATE INDEX IF NOT EXISTS generation_jobs_claim_idx
                    ON generation_jobs(status, available_at, created_at);
                CREATE INDEX IF NOT EXISTS generation_jobs_owner_idx
                    ON generation_jobs(tenant_id, owner_subject, created_at DESC);
                CREATE TABLE IF NOT EXISTS generation_job_events (
                    event_id TEXT PRIMARY KEY,
                    job_id TEXT NOT NULL REFERENCES generation_jobs(job_id),
                    tenant_id TEXT NOT NULL,
                    sequence INTEGER NOT NULL,
                    actor_subject TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    from_status TEXT,
                    to_status TEXT NOT NULL,
                    reason_code TEXT,
                    created_at REAL NOT NULL,
                    UNIQUE(job_id, sequence)
                );
                CREATE TABLE IF NOT EXISTS generation_resource_outbox (
                    event_id TEXT PRIMARY KEY,
                    job_id TEXT NOT NULL UNIQUE REFERENCES generation_jobs(job_id),
                    tenant_id TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    state TEXT NOT NULL CHECK(state IN ('pending','dispatching','dispatched','dead')),
                    attempts INTEGER NOT NULL DEFAULT 0,
                    available_at REAL NOT NULL,
                    lease_token TEXT,
                    lease_expires_at REAL,
                    last_error TEXT,
                    result_synced INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS generation_resource_outbox_pending
                    ON generation_resource_outbox(state,available_at,created_at);
            """)
            outbox_columns = {
                row["name"] for row in connection.execute(
                    "PRAGMA table_info(generation_resource_outbox)"
                ).fetchall()
            }
            if "result_synced" not in outbox_columns:
                connection.execute(
                    "ALTER TABLE generation_resource_outbox "
                    "ADD COLUMN result_synced INTEGER NOT NULL DEFAULT 0"
                )
        # Upgrade existing queued jobs into the dispatch outbox exactly once.
        from core24k.jobs.outbox import resource_request_for_job
        with self._transaction() as db:
            rows = db.execute(
                f"""SELECT {_COLUMNS} FROM generation_jobs j
                WHERE j.status='queued' AND NOT EXISTS (
                    SELECT 1 FROM generation_resource_outbox o WHERE o.job_id=j.job_id
                )"""
            ).fetchall()
            for row in rows:
                job = _job(row)
                resource_request = resource_request_for_job(job)
                db.execute(
                    """INSERT INTO generation_resource_outbox
                    (event_id,job_id,tenant_id,payload,state,attempts,available_at,
                     created_at,updated_at)
                    VALUES(?,?,?,?,'pending',0,?,?,?)""",
                    (str(uuid4()), job.job_id, job.tenant_id,
                     json.dumps(resource_request, sort_keys=True, separators=(",", ":")),
                     job.created_at, job.created_at, job.created_at),
                )

    @staticmethod
    def _event(
        db: sqlite3.Connection, job: GenerationJob, actor: str, event_type: str,
        old: JobStatus | None, new: JobStatus, now: float, reason: str | None = None,
    ) -> None:
        sequence = db.execute(
            "SELECT COALESCE(MAX(sequence), 0) + 1 FROM generation_job_events WHERE job_id = ?",
            (job.job_id,),
        ).fetchone()[0]
        db.execute(
            """INSERT INTO generation_job_events
            (event_id, job_id, tenant_id, sequence, actor_subject, event_type,
             from_status, to_status, reason_code, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (str(uuid4()), job.job_id, job.tenant_id, sequence, actor, event_type,
             old.value if old else None, new.value, reason, now),
        )

    @staticmethod
    def _save(db: sqlite3.Connection, job: GenerationJob) -> None:
        db.execute(
            """UPDATE generation_jobs SET status=?, attempt_count=?, updated_at=?,
            available_at=?, lease_owner=?, lease_token=?, lease_expires_at=?,
            cancel_requested=?, error_code=?, result_ref=?, finished_at=?
            WHERE job_id=?""",
            (job.status.value, job.attempt_count, job.updated_at, job.available_at,
             job.lease_owner, job.lease_token, job.lease_expires_at,
             int(job.cancel_requested), job.error_code, job.result_ref,
             job.finished_at, job.job_id),
        )

    @staticmethod
    def _owned(db: sqlite3.Connection, job_id: str, context: PrincipalContext) -> GenerationJob:
        row = db.execute(
            f"SELECT {_COLUMNS} FROM generation_jobs WHERE job_id=? AND tenant_id=? AND owner_subject=?",
            (job_id, context.tenant.tenant_id, context.principal.user_id),
        ).fetchone()
        if row is None:
            raise JobNotFound("job is private or unavailable")
        return _job(row)

    @staticmethod
    def _leased(
        db: sqlite3.Connection, job_id: str, token: str,
        context: PrincipalContext, now: float,
    ) -> GenerationJob:
        job = SQLiteGenerationJobRepository._owned(db, job_id, context)
        if (job.status is not JobStatus.RUNNING or job.lease_token != token
                or job.lease_expires_at is None or job.lease_expires_at <= now):
            raise LeaseLost("worker lease is missing, expired, or belongs to another worker")
        return job

    def create(self, job: GenerationJob, context: PrincipalContext) -> GenerationJob:
        require_same_tenant(job.tenant_id, context)
        if job.owner_subject != context.principal.user_id:
            raise JobNotFound("job owner must match authenticated account")
        with self._transaction() as db:
            existing = db.execute(
                f"""SELECT {_COLUMNS} FROM generation_jobs
                WHERE tenant_id=? AND owner_subject=? AND idempotency_key=?""",
                (job.tenant_id, job.owner_subject, job.idempotency_key),
            ).fetchone()
            if existing is not None:
                saved = _job(existing)
                if saved.request_hash != job.request_hash:
                    raise IdempotencyConflict("idempotency key belongs to a different request")
                return saved
            try:
                db.execute(
                    """INSERT INTO generation_jobs
                    (job_id, tenant_id, owner_subject, profile_id, operation, payload,
                     request_hash, idempotency_key, status, attempt_count, max_attempts,
                     created_at, updated_at, available_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (job.job_id, job.tenant_id, job.owner_subject, job.profile_id,
                     job.operation.value, json.dumps(dict(job.payload), sort_keys=True),
                     job.request_hash, job.idempotency_key, job.status.value,
                     job.attempt_count, job.max_attempts, job.created_at,
                     job.updated_at, job.available_at),
                )
            except sqlite3.IntegrityError as exc:
                raise JobConflict("job id or idempotency key already exists") from exc
            self._event(db, job, job.owner_subject, "job.queued", None, job.status, job.created_at)
            # The user-visible job and dispatch intent commit atomically.
            from core24k.jobs.outbox import resource_request_for_job
            resource_request = resource_request_for_job(job)
            db.execute(
                """INSERT INTO generation_resource_outbox
                (event_id,job_id,tenant_id,payload,state,attempts,available_at,
                 created_at,updated_at)
                VALUES(?,?,?,?, 'pending',0,?,?,?)""",
                (str(uuid4()), job.job_id, job.tenant_id,
                 json.dumps(resource_request, sort_keys=True, separators=(",", ":")),
                 job.created_at, job.created_at, job.created_at),
            )
            return job

    def get(self, job_id: str, context: PrincipalContext) -> GenerationJob:
        with self._connection() as db:
            return self._owned(db, job_id, context)

    def list_for(self, context: PrincipalContext, limit: int = 50) -> tuple[GenerationJob, ...]:
        if not 1 <= limit <= 200:
            raise ValueError("limit must be between 1 and 200")
        with self._connection() as db:
            rows = db.execute(
                f"""SELECT {_COLUMNS} FROM generation_jobs
                WHERE tenant_id=? AND owner_subject=? ORDER BY created_at DESC, job_id DESC LIMIT ?""",
                (context.tenant.tenant_id, context.principal.user_id, limit),
            ).fetchall()
            return tuple(_job(row) for row in rows)

    def claim_next(
        self, context: PrincipalContext, worker_id: str, now: float, lease_seconds: int,
        job_id: str | None = None,
    ) -> GenerationJob | None:
        if not worker_id.strip() or not 1 <= lease_seconds <= 3600:
            raise ValueError("worker_id and a lease between 1 and 3600 seconds are required")
        with self._transaction() as db:
            expired_rows = db.execute(
                f"""SELECT {_COLUMNS} FROM generation_jobs
                WHERE tenant_id=? AND status='running' AND lease_expires_at<=?""",
                (context.tenant.tenant_id, now),
            ).fetchall()
            for row in expired_rows:
                old = _job(row)
                status = (JobStatus.CANCELLED if old.cancel_requested else
                          JobStatus.QUEUED if old.attempt_count < old.max_attempts else JobStatus.FAILED)
                updated = GenerationJob(
                    **{**old.__dict__, "status": status, "lease_owner": None,
                       "lease_token": None, "lease_expires_at": None,
                       "error_code": "lease_expired", "available_at": now,
                       "updated_at": now, "finished_at": now if status in (JobStatus.FAILED, JobStatus.CANCELLED) else None}
                )
                self._save(db, updated)
                self._event(db, updated, worker_id, "job.lease_expired",
                            JobStatus.RUNNING, status, now, "lease_expired")
                if status is JobStatus.QUEUED:
                    # A recovered job must be dispatchable again after a process/worker crash.
                    db.execute(
                        """UPDATE generation_resource_outbox
                        SET state='pending',available_at=?,lease_token=NULL,
                            lease_expires_at=NULL,last_error=NULL,result_synced=0,updated_at=?
                        WHERE job_id=? AND state IN ('dispatched','dispatching','dead')""",
                        (now, now, old.job_id),
                    )
            query = f"""SELECT {_COLUMNS} FROM generation_jobs
                WHERE tenant_id=? AND status='queued' AND cancel_requested=0 AND available_at<=?"""
            args: tuple[object, ...] = (context.tenant.tenant_id, now)
            if job_id is not None:
                query += " AND job_id=? AND owner_subject=?"
                args += (job_id, context.principal.user_id)
            query += " ORDER BY available_at, created_at, job_id LIMIT 1"
            row = db.execute(query, args).fetchone()
            if row is None:
                return None
            old = _job(row)
            claimed = GenerationJob(
                **{**old.__dict__, "status": JobStatus.RUNNING,
                   "attempt_count": old.attempt_count + 1, "lease_owner": worker_id,
                   "lease_token": str(uuid4()), "lease_expires_at": now + lease_seconds,
                   "updated_at": now}
            )
            self._save(db, claimed)
            self._event(db, claimed, worker_id, "job.claimed",
                        JobStatus.QUEUED, JobStatus.RUNNING, now)
            return claimed

    def heartbeat(self, job_id: str, lease_token: str, context: PrincipalContext,
                  now: float, lease_seconds: int) -> GenerationJob:
        if not 1 <= lease_seconds <= 3600:
            raise ValueError("lease_seconds must be between 1 and 3600")
        with self._transaction() as db:
            job = self._leased(db, job_id, lease_token, context, now)
            if job.cancel_requested:
                raise JobConflict("cancellation has been requested")
            updated = GenerationJob(**{**job.__dict__, "lease_expires_at": now + lease_seconds,
                                       "updated_at": now})
            self._save(db, updated)
            return updated

    def report_progress(self, job_id: str, lease_token: str, context: PrincipalContext,
                        now: float, progress: int) -> None:
        if type(progress) is not int or not 0 <= progress <= 100:
            raise ValueError("progress must be an integer from 0 to 100")
        with self._transaction() as db:
            job = self._leased(db, job_id, lease_token, context, now)
            if job.cancel_requested:
                raise JobConflict("cancellation has been requested")
            row = db.execute(
                """SELECT reason_code FROM generation_job_events
                WHERE job_id=? AND event_type=? AND sequence > COALESCE((
                    SELECT MAX(sequence) FROM generation_job_events
                    WHERE job_id=? AND event_type=?
                ), 0) ORDER BY sequence DESC LIMIT 1""",
                (job_id, "job.progress", job_id, "job.claimed"),
            ).fetchone()
            previous = int(row[0][9:]) if row and row[0] and row[0].startswith("progress:") else 0
            if progress <= previous:
                return
            self._event(db, job, job.lease_owner or job.owner_subject, "job.progress",
                        JobStatus.RUNNING, JobStatus.RUNNING, now, f"progress:{progress}")

    def complete(self, job_id: str, lease_token: str, context: PrincipalContext,
                 now: float, result_ref: str) -> GenerationJob:
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", result_ref):
            raise ValueError("result_ref must be an opaque private asset identifier, not a URL")
        with self._transaction() as db:
            job = self._leased(db, job_id, lease_token, context, now)
            if job.cancel_requested:
                raise JobConflict("cancellation has been requested; acknowledge cancellation instead")
            updated = GenerationJob(**{**job.__dict__, "status": JobStatus.SUCCEEDED,
                "result_ref": result_ref, "updated_at": now, "finished_at": now,
                "lease_owner": None, "lease_token": None, "lease_expires_at": None})
            self._save(db, updated)
            self._event(db, updated, job.lease_owner or job.owner_subject,
                        "job.succeeded", JobStatus.RUNNING, JobStatus.SUCCEEDED, now)
            return updated

    def fail(self, job_id: str, lease_token: str, context: PrincipalContext,
             now: float, error_code: str, retry_delay: float, retryable: bool = True) -> GenerationJob:
        if (not error_code or len(error_code) > 96 or not math.isfinite(retry_delay)
                or retry_delay < 0 or retry_delay > 86400):
            raise ValueError("a bounded error code and retry delay between 0 and 86400 seconds are required")
        with self._transaction() as db:
            job = self._leased(db, job_id, lease_token, context, now)
            status = JobStatus.QUEUED if retryable and job.attempt_count < job.max_attempts else JobStatus.FAILED
            updated = GenerationJob(**{**job.__dict__, "status": status, "error_code": error_code,
                "updated_at": now, "available_at": now + retry_delay if status is JobStatus.QUEUED else now,
                "finished_at": now if status is JobStatus.FAILED else None,
                "lease_owner": None, "lease_token": None, "lease_expires_at": None})
            self._save(db, updated)
            event = "job.retry_scheduled" if status is JobStatus.QUEUED else "job.failed"
            self._event(db, updated, job.lease_owner or job.owner_subject, event,
                        JobStatus.RUNNING, status, now, error_code)
            if status is JobStatus.QUEUED:
                db.execute(
                    """UPDATE generation_resource_outbox
                    SET state='pending',available_at=?,lease_token=NULL,
                        lease_expires_at=NULL,last_error=NULL,result_synced=0,updated_at=?
                    WHERE job_id=? AND state IN ('dispatched','dispatching','dead')""",
                    (updated.available_at, now, job_id),
                )
            return updated

    def cancel(self, job_id: str, context: PrincipalContext, now: float) -> GenerationJob:
        with self._transaction() as db:
            job = self._owned(db, job_id, context)
            if job.status in (JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED):
                return job
            if job.status is JobStatus.QUEUED:
                updated = GenerationJob(**{**job.__dict__, "status": JobStatus.CANCELLED,
                                           "updated_at": now, "finished_at": now})
                self._event(db, updated, context.principal.user_id, "job.cancelled",
                            JobStatus.QUEUED, JobStatus.CANCELLED, now)
            else:
                updated = GenerationJob(**{**job.__dict__, "cancel_requested": True, "updated_at": now})
                self._event(db, updated, context.principal.user_id, "job.cancel_requested",
                            JobStatus.RUNNING, JobStatus.RUNNING, now)
            self._save(db, updated)
            return updated

    def acknowledge_cancel(self, job_id: str, lease_token: str, context: PrincipalContext,
                           now: float) -> GenerationJob:
        with self._transaction() as db:
            job = self._leased(db, job_id, lease_token, context, now)
            if not job.cancel_requested:
                raise JobConflict("cancellation was not requested")
            updated = GenerationJob(**{**job.__dict__, "status": JobStatus.CANCELLED,
                "updated_at": now, "finished_at": now, "lease_owner": None,
                "lease_token": None, "lease_expires_at": None})
            self._save(db, updated)
            self._event(db, updated, job.lease_owner or job.owner_subject, "job.cancelled",
                        JobStatus.RUNNING, JobStatus.CANCELLED, now)
            return updated

    def claim_resource_outbox(
        self, *, now: float, lease_seconds: int = 30, limit: int = 20,
    ) -> tuple[dict[str, object], ...]:
        if not 1 <= lease_seconds <= 300 or not 1 <= limit <= 100:
            raise ValueError("invalid outbox claim limits")
        claimed: list[dict[str, object]] = []
        with self._transaction() as db:
            rows = db.execute(
                """SELECT event_id,job_id,tenant_id,payload,attempts
                FROM generation_resource_outbox
                WHERE (state='pending' AND available_at<=?)
                   OR (state='dispatching' AND lease_expires_at<=?)
                ORDER BY created_at,event_id LIMIT ?""",
                (now, now, limit),
            ).fetchall()
            for row in rows:
                token = str(uuid4())
                updated = db.execute(
                    """UPDATE generation_resource_outbox
                    SET state='dispatching',attempts=attempts+1,lease_token=?,
                        lease_expires_at=?,updated_at=?
                    WHERE event_id=? AND (
                        (state='pending' AND available_at<=?)
                        OR (state='dispatching' AND lease_expires_at<=?)
                    )""",
                    (token, now + lease_seconds, now, row["event_id"], now, now),
                )
                if updated.rowcount != 1:
                    continue
                claimed.append({
                    "event_id": row["event_id"], "job_id": row["job_id"],
                    "tenant_id": row["tenant_id"], "payload": json.loads(row["payload"]),
                    "attempt": int(row["attempts"]) + 1, "lease_token": token,
                })
        return tuple(claimed)

    def mark_resource_outbox_dispatched(
        self, event_id: str, lease_token: str, *, now: float,
    ) -> None:
        with self._transaction() as db:
            changed = db.execute(
                """UPDATE generation_resource_outbox
                SET state='dispatched',lease_token=NULL,lease_expires_at=NULL,
                    last_error=NULL,updated_at=?
                WHERE event_id=? AND state='dispatching' AND lease_token=?
                  AND lease_expires_at>?""",
                (now, event_id, lease_token, now),
            )
            if changed.rowcount != 1:
                raise LeaseLost("outbox dispatch lease was lost")

    def retry_resource_outbox(
        self, event_id: str, lease_token: str, *, now: float,
        error_code: str, retry_delay: float, max_attempts: int = 12,
    ) -> None:
        if (not re.fullmatch(r"[a-z0-9_.-]{1,96}", error_code)
                or not 0 <= retry_delay <= 86400 or not 1 <= max_attempts <= 100):
            raise ValueError("invalid outbox retry policy")
        with self._transaction() as db:
            row = db.execute(
                """SELECT attempts FROM generation_resource_outbox
                WHERE event_id=? AND state='dispatching' AND lease_token=?
                  AND lease_expires_at>?""",
                (event_id, lease_token, now),
            ).fetchone()
            if row is None:
                raise LeaseLost("outbox dispatch lease was lost")
            state = "dead" if int(row["attempts"]) >= max_attempts else "pending"
            db.execute(
                """UPDATE generation_resource_outbox
                SET state=?,available_at=?,lease_token=NULL,lease_expires_at=NULL,
                    last_error=?,updated_at=? WHERE event_id=?""",
                (state, now + retry_delay, error_code, now, event_id),
            )

    def list_dispatched_resource_outbox(
        self, *, limit: int = 100,
    ) -> tuple[dict[str, str], ...]:
        if not 1 <= limit <= 500:
            raise ValueError("outbox reconciliation limit must be between 1 and 500")
        with self._connection() as db:
            rows = db.execute(
                """SELECT event_id,job_id,tenant_id FROM generation_resource_outbox
                WHERE state='dispatched' AND result_synced=0
                ORDER BY updated_at,event_id LIMIT ?""",
                (limit,),
            ).fetchall()
            return tuple({
                "event_id": row["event_id"], "job_id": row["job_id"],
                "tenant_id": row["tenant_id"],
            } for row in rows)

    def reconcile_resource_success(
        self, job_id: str, tenant_id: str, result_ref: str, *, now: float,
    ) -> bool:
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", result_ref):
            raise ValueError("result_ref must be an opaque private asset identifier")
        with self._transaction() as db:
            row = db.execute(
                f"SELECT {_COLUMNS} FROM generation_jobs WHERE job_id=? AND tenant_id=?",
                (job_id, tenant_id),
            ).fetchone()
            if row is None:
                return False
            job = _job(row)
            if job.status in (JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED):
                # The user-visible terminal decision wins over a late remote result.
                return True
            updated = GenerationJob(**{
                **job.__dict__, "status": JobStatus.SUCCEEDED, "result_ref": result_ref,
                "updated_at": now, "finished_at": now, "lease_owner": None,
                "lease_token": None, "lease_expires_at": None,
            })
            self._save(db, updated)
            self._event(
                db, updated, "resource_scheduler", "job.succeeded",
                job.status, JobStatus.SUCCEEDED, now,
            )
            return True

    def reconcile_resource_failure(
        self, job_id: str, tenant_id: str, *, now: float,
    ) -> bool:
        with self._transaction() as db:
            row = db.execute(
                f"SELECT {_COLUMNS} FROM generation_jobs WHERE job_id=? AND tenant_id=?",
                (job_id, tenant_id),
            ).fetchone()
            if row is None:
                return False
            job = _job(row)
            if job.status in (JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED):
                return True
            updated = GenerationJob(**{
                **job.__dict__, "status": JobStatus.FAILED,
                "error_code": "resource_execution_failed", "updated_at": now,
                "finished_at": now, "lease_owner": None, "lease_token": None,
                "lease_expires_at": None,
            })
            self._save(db, updated)
            self._event(
                db, updated, "resource_scheduler", "job.failed",
                job.status, JobStatus.FAILED, now, "resource_execution_failed",
            )
            return True

    def mark_resource_result_synced(self, event_id: str, *, now: float) -> None:
        with self._transaction() as db:
            db.execute(
                """UPDATE generation_resource_outbox
                SET result_synced=1,updated_at=?
                WHERE event_id=? AND state='dispatched'""",
                (now, event_id),
            )

    def events_for(self, job_id: str, context: PrincipalContext) -> tuple[JobEvent, ...]:
        self.get(job_id, context)
        with self._connection() as db:
            rows = db.execute(
                """SELECT event_id, job_id, tenant_id, sequence, actor_subject, event_type,
                from_status, to_status, reason_code, created_at FROM generation_job_events
                WHERE job_id=? AND tenant_id=? ORDER BY sequence""",
                (job_id, context.tenant.tenant_id),
            ).fetchall()
            return tuple(JobEvent(
                event_id=row[0], job_id=row[1], tenant_id=row[2], sequence=row[3],
                actor_subject=row[4], event_type=row[5], from_status=row[6],
                to_status=row[7], reason_code=row[8], created_at=row[9],
            ) for row in rows)
