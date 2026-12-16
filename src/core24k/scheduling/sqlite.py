"""Durable, process-safe resource scheduler with monotonic fencing tokens.

SQLite is the zero-dependency single-host backend. Multiple local processes may
share the database; multi-host deployment requires the PostgreSQL implementation.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator
from uuid import uuid4

from core24k.scheduling.resources import ResourceRequest, WorkerCapacity


@dataclass(frozen=True)
class DurableResourceLease:
    lease_id: str
    request_id: str
    tenant_id: str
    worker_id: str
    memory_mb: int
    expires_at: float
    attempt: int
    ram_mb: int
    vram_mb: int
    fencing_token: int


def _request_json(request: ResourceRequest) -> str:
    value = asdict(request)
    value["required_capabilities"] = sorted(request.required_capabilities)
    value["supported_devices"] = list(request.supported_devices)
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _request_from_json(payload: str) -> ResourceRequest:
    value = json.loads(payload)
    value["required_capabilities"] = frozenset(value["required_capabilities"])
    value["supported_devices"] = tuple(value["supported_devices"])
    return ResourceRequest(**value)


class SQLiteResourceScheduler:
    """Durable scheduler; every claim/renew/finish is serialized by BEGIN IMMEDIATE."""

    def __init__(
        self, database_path: str | Path, *, lease_seconds: int = 120,
        max_active_per_tenant: int = 2,
    ) -> None:
        if not 1 <= lease_seconds <= 3600 or max_active_per_tenant < 1:
            raise ValueError("invalid scheduler limits")
        self.database_path = str(Path(database_path).expanduser())
        if self.database_path == ":memory:":
            raise ValueError("durable scheduler requires a file-backed SQLite database")
        Path(self.database_path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        self.lease_seconds = lease_seconds
        self.max_active_per_tenant = max_active_per_tenant
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.database_path, timeout=30, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=30000")
        db.execute("PRAGMA foreign_keys=ON")
        return db

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        db = self._connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        db = self._connect()
        try:
            yield db
        finally:
            db.close()

    def _initialize(self) -> None:
        with self._connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS resource_workers (
                    worker_id TEXT PRIMARY KEY, payload TEXT NOT NULL, updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS resource_requests (
                    request_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL,
                    payload TEXT NOT NULL, state TEXT NOT NULL,
                    attempt INTEGER NOT NULL DEFAULT 0, fence INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS resource_requests_queue
                    ON resource_requests(state, created_at, request_id);
                CREATE TABLE IF NOT EXISTS resource_leases (
                    lease_id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL UNIQUE REFERENCES resource_requests(request_id),
                    tenant_id TEXT NOT NULL, worker_id TEXT NOT NULL,
                    memory_mb INTEGER NOT NULL, ram_mb INTEGER NOT NULL, vram_mb INTEGER NOT NULL,
                    expires_at REAL NOT NULL, attempt INTEGER NOT NULL, fencing_token INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS resource_leases_worker
                    ON resource_leases(worker_id, expires_at);
                CREATE TABLE IF NOT EXISTS resource_events (
                    event_id TEXT PRIMARY KEY, request_id TEXT NOT NULL,
                    event_type TEXT NOT NULL, worker_id TEXT, fencing_token INTEGER NOT NULL,
                    occurred_at REAL NOT NULL, detail TEXT
                );
                CREATE TABLE IF NOT EXISTS resource_results (
                    request_id TEXT PRIMARY KEY REFERENCES resource_requests(request_id),
                    tenant_id TEXT NOT NULL, result_refs TEXT NOT NULL,
                    metadata TEXT NOT NULL, created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS resource_results_tenant
                    ON resource_results(tenant_id,created_at);
            """)

    @staticmethod
    def _worker(row: sqlite3.Row) -> WorkerCapacity:
        value = json.loads(row["payload"])
        value["capabilities"] = frozenset(value["capabilities"])
        return WorkerCapacity(**value)

    @staticmethod
    def _lease(row: sqlite3.Row) -> DurableResourceLease:
        return DurableResourceLease(
            lease_id=row["lease_id"], request_id=row["request_id"],
            tenant_id=row["tenant_id"], worker_id=row["worker_id"],
            memory_mb=row["memory_mb"], expires_at=row["expires_at"],
            attempt=row["attempt"], ram_mb=row["ram_mb"], vram_mb=row["vram_mb"],
            fencing_token=row["fencing_token"],
        )

    @staticmethod
    def _event(db: sqlite3.Connection, request_id: str, kind: str, now: float,
               worker_id: str | None = None, fence: int = 0, detail: str | None = None) -> None:
        db.execute(
            """INSERT INTO resource_events
            (event_id,request_id,event_type,worker_id,fencing_token,occurred_at,detail)
            VALUES (?,?,?,?,?,?,?)""",
            (str(uuid4()), request_id, kind, worker_id, fence, now, detail),
        )

    def register_worker(self, worker: WorkerCapacity, *, now: float = 0.0) -> None:
        payload = asdict(worker)
        payload["capabilities"] = sorted(worker.capabilities)
        with self._transaction() as db:
            db.execute(
                """INSERT INTO resource_workers(worker_id,payload,updated_at) VALUES(?,?,?)
                ON CONFLICT(worker_id) DO UPDATE SET payload=excluded.payload,
                updated_at=excluded.updated_at""",
                (worker.worker_id, json.dumps(payload, sort_keys=True), now),
            )

    def heartbeat_worker(self, worker_id: str, *, healthy: bool, now: float = 0.0) -> None:
        with self._transaction() as db:
            row = db.execute("SELECT payload FROM resource_workers WHERE worker_id=?",
                             (worker_id,)).fetchone()
            if row is None:
                raise KeyError("worker not registered")
            value = json.loads(row["payload"])
            value["healthy"] = healthy
            db.execute("UPDATE resource_workers SET payload=?,updated_at=? WHERE worker_id=?",
                       (json.dumps(value, sort_keys=True), now, worker_id))

    def submit(self, request: ResourceRequest) -> None:
        """Idempotent by request ID so an outbox retry cannot duplicate work."""
        payload = _request_json(request)
        with self._transaction() as db:
            inserted = db.execute(
                """INSERT INTO resource_requests
                (request_id,tenant_id,payload,state,attempt,fence,created_at)
                VALUES(?,?,?,'queued',0,0,?)
                ON CONFLICT(request_id) DO NOTHING""",
                (request.request_id, request.tenant_id, payload, request.submitted_at),
            )
            if inserted.rowcount == 1:
                return
            existing = db.execute(
                "SELECT tenant_id,payload FROM resource_requests WHERE request_id=?",
                (request.request_id,),
            ).fetchone()
            if (existing is None or existing["tenant_id"] != request.tenant_id
                    or existing["payload"] != payload):
                raise ValueError("request ID already exists with a different task contract")

    def _recover_expired(self, db: sqlite3.Connection, now: float) -> None:
        rows = db.execute(
            """SELECT l.*,r.payload,r.attempt AS request_attempt
            FROM resource_leases l JOIN resource_requests r USING(request_id)
            WHERE l.expires_at<=?""", (now,),
        ).fetchall()
        for row in rows:
            request = _request_from_json(row["payload"])
            attempt = row["attempt"] + 1
            state = "failed" if attempt >= request.max_attempts else "queued"
            db.execute("UPDATE resource_requests SET state=?,attempt=? WHERE request_id=?",
                       (state, attempt, request.request_id))
            db.execute("DELETE FROM resource_leases WHERE lease_id=?", (row["lease_id"],))
            self._event(db, request.request_id, "lease.expired", now, row["worker_id"],
                        row["fencing_token"], state)

    def schedule(self, *, now: float, worker_id: str | None = None) -> tuple[DurableResourceLease, ...]:
        allocated: list[DurableResourceLease] = []
        with self._transaction() as db:
            self._recover_expired(db, now)
            workers = [self._worker(row) for row in db.execute(
                "SELECT payload FROM resource_workers").fetchall()]
            active = db.execute("SELECT * FROM resource_leases WHERE expires_at>?", (now,)).fetchall()
            active_by_worker: dict[str, list[sqlite3.Row]] = {}
            active_by_tenant: dict[str, int] = {}
            for lease in active:
                active_by_worker.setdefault(lease["worker_id"], []).append(lease)
                active_by_tenant[lease["tenant_id"]] = active_by_tenant.get(lease["tenant_id"], 0) + 1
            queued = db.execute(
                "SELECT * FROM resource_requests WHERE state='queued'"
            ).fetchall()
            queued = sorted(
                queued,
                key=lambda row: (
                    -_request_from_json(row["payload"]).priority,
                    row["created_at"], row["request_id"],
                ),
            )
            for row in queued:
                request = _request_from_json(row["payload"])
                if active_by_tenant.get(request.tenant_id, 0) >= self.max_active_per_tenant:
                    continue
                candidates = []
                for worker in workers:
                    if worker_id is not None and worker.worker_id != worker_id:
                        continue
                    leases = active_by_worker.get(worker.worker_id, [])
                    if not worker.healthy or len(leases) >= worker.max_concurrent:
                        continue
                    if worker.device not in request.supported_devices:
                        continue
                    if request.requires_gpu and worker.device == "cpu":
                        continue
                    if not request.required_capabilities.issubset(worker.capabilities):
                        continue
                    used_ram = sum(item["ram_mb"] for item in leases)
                    used_vram = sum(item["vram_mb"] for item in leases)
                    used_mem = sum(item["memory_mb"] for item in leases)
                    if worker.ram_capacity_mb-used_ram < request.minimum_ram_mb:
                        continue
                    if worker.vram_capacity_mb-used_vram < request.minimum_vram_mb:
                        continue
                    if worker.memory_mb-used_mem < request.memory_mb:
                        continue
                    remaining = (worker.ram_capacity_mb-used_ram-request.minimum_ram_mb
                                 + worker.vram_capacity_mb-used_vram-request.minimum_vram_mb
                                 + worker.memory_mb-used_mem-request.memory_mb)
                    candidates.append((remaining, len(leases), worker.worker_id, worker))
                if not candidates:
                    continue
                worker = min(candidates, key=lambda item: item[:3])[3]
                fence = row["fence"] + 1
                lease = DurableResourceLease(
                    str(uuid4()), request.request_id, request.tenant_id, worker.worker_id,
                    request.memory_mb, now+self.lease_seconds, row["attempt"],
                    request.minimum_ram_mb, request.minimum_vram_mb, fence,
                )
                db.execute(
                    """INSERT INTO resource_leases
                    (lease_id,request_id,tenant_id,worker_id,memory_mb,ram_mb,vram_mb,
                     expires_at,attempt,fencing_token) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                    (lease.lease_id, lease.request_id, lease.tenant_id, lease.worker_id,
                     lease.memory_mb, lease.ram_mb, lease.vram_mb, lease.expires_at,
                     lease.attempt, lease.fencing_token),
                )
                db.execute("UPDATE resource_requests SET state='running',fence=? WHERE request_id=?",
                           (fence, request.request_id))
                self._event(db, request.request_id, "lease.issued", now, worker.worker_id, fence)
                allocated.append(lease)
                active_by_worker.setdefault(worker.worker_id, []).append({
                    "ram_mb": lease.ram_mb, "vram_mb": lease.vram_mb,
                    "memory_mb": lease.memory_mb, "worker_id": worker.worker_id,
                })
                active_by_tenant[request.tenant_id] = active_by_tenant.get(request.tenant_id, 0)+1
        return tuple(allocated)

    @staticmethod
    def _owned(db: sqlite3.Connection, lease_id: str, tenant_id: str,
               worker_id: str, fencing_token: int, now: float) -> sqlite3.Row:
        row = db.execute(
            """SELECT * FROM resource_leases WHERE lease_id=? AND tenant_id=?
            AND worker_id=? AND fencing_token=? AND expires_at>?""",
            (lease_id, tenant_id, worker_id, fencing_token, now),
        ).fetchone()
        if row is None:
            raise LookupError("lease expired, superseded, or not owned by worker")
        return row

    def renew(self, lease_id: str, *, tenant_id: str, worker_id: str,
              fencing_token: int, now: float) -> DurableResourceLease:
        with self._transaction() as db:
            row = self._owned(db, lease_id, tenant_id, worker_id, fencing_token, now)
            expiry = now+self.lease_seconds
            db.execute("UPDATE resource_leases SET expires_at=? WHERE lease_id=?",
                       (expiry, lease_id))
            return self._lease(db.execute("SELECT * FROM resource_leases WHERE lease_id=?",
                                           (lease_id,)).fetchone())

    def complete(self, lease_id: str, *, tenant_id: str, worker_id: str,
                 fencing_token: int, now: float, result_refs: tuple[str, ...] = (),
                 metadata: dict | None = None) -> None:
        with self._transaction() as db:
            row = self._owned(db, lease_id, tenant_id, worker_id, fencing_token, now)
            db.execute("UPDATE resource_requests SET state='completed' WHERE request_id=?",
                       (row["request_id"],))
            db.execute("DELETE FROM resource_leases WHERE lease_id=?", (lease_id,))
            normalized_refs = tuple(result_refs)
            if not normalized_refs:
                raise ValueError("completed resource requests require at least one result reference")
            detail = json.dumps({"result_refs": list(normalized_refs), "metadata": metadata or {}}, sort_keys=True)
            db.execute(
                """INSERT INTO resource_results
                (request_id,tenant_id,result_refs,metadata,created_at)
                VALUES(?,?,?,?,?)""",
                (row["request_id"], tenant_id, json.dumps(normalized_refs),
                 json.dumps(metadata or {}, sort_keys=True), now),
            )
            self._event(db, row["request_id"], "request.completed", now, worker_id, fencing_token, detail)

    def fail(self, lease_id: str, *, tenant_id: str, worker_id: str,
             fencing_token: int, now: float, retryable: bool = True) -> None:
        with self._transaction() as db:
            row = self._owned(db, lease_id, tenant_id, worker_id, fencing_token, now)
            request_row = db.execute("SELECT payload FROM resource_requests WHERE request_id=?",
                                     (row["request_id"],)).fetchone()
            request = _request_from_json(request_row["payload"])
            attempt = row["attempt"]+1
            state = "queued" if retryable and attempt < request.max_attempts else "failed"
            db.execute("UPDATE resource_requests SET state=?,attempt=? WHERE request_id=?",
                       (state, attempt, row["request_id"]))
            db.execute("DELETE FROM resource_leases WHERE lease_id=?", (lease_id,))
            self._event(db, row["request_id"], "request.failed", now, worker_id,
                        fencing_token, state)

    def release(self, lease_id: str, *, tenant_id: str, worker_id: str,
                fencing_token: int, now: float) -> None:
        with self._transaction() as db:
            row = self._owned(db, lease_id, tenant_id, worker_id, fencing_token, now)
            db.execute("UPDATE resource_requests SET state='cancelled' WHERE request_id=?",
                       (row["request_id"],))
            db.execute("DELETE FROM resource_leases WHERE lease_id=?", (lease_id,))
            self._event(db, row["request_id"], "request.cancelled", now, worker_id, fencing_token)


    def get_status(self, request_id: str, *, tenant_id: str) -> str:
        """Read a task state only inside its owning tenant scope."""
        with self._connection() as db:
            row = db.execute(
                "SELECT state FROM resource_requests WHERE request_id=? AND tenant_id=?",
                (request_id, tenant_id),
            ).fetchone()
            if row is None:
                raise LookupError("resource task unavailable")
            return str(row["state"])

    def get_result(self, request_id: str, *, tenant_id: str) -> dict[str, object]:
        """Return persisted output references only to the owning tenant."""
        with self._connection() as db:
            row = db.execute(
                """SELECT result_refs,metadata,created_at FROM resource_results
                WHERE request_id=? AND tenant_id=?""",
                (request_id, tenant_id),
            ).fetchone()
            if row is None:
                raise LookupError("resource result unavailable")
            return {
                "request_id": request_id,
                "result_refs": tuple(json.loads(row["result_refs"])),
                "metadata": json.loads(row["metadata"]),
                "created_at": row["created_at"],
            }

    def get_request(self, request_id: str) -> ResourceRequest:
        """Return the persisted task contract for an internally claimed lease."""
        table = "resource_requests"
        with self._connection() as db:
            row = db.execute(
                f"SELECT payload,state FROM {table} WHERE request_id=?",
                (request_id,),
            ).fetchone()
            if row is None or row["state"] != "running":
                raise LookupError("running resource request unavailable")
            return _request_from_json(row["payload"])

    def get_request_for_lease(
        self, lease_id: str, *, worker_id: str, fencing_token: int, now: float,
    ) -> ResourceRequest:
        """Read task data only through the worker's current, unexpired fenced lease."""
        with self._connection() as db:
            row = db.execute(
                """SELECT r.payload FROM resource_requests r
                JOIN resource_leases l USING(request_id)
                WHERE l.lease_id=? AND l.worker_id=? AND l.fencing_token=?
                AND l.expires_at>? AND r.state='running'""",
                (lease_id, worker_id, fencing_token, now),
            ).fetchone()
            if row is None:
                raise LookupError("task is not available through this active worker lease")
            return _request_from_json(row["payload"])


