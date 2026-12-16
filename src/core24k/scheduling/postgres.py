"""PostgreSQL-backed resource scheduler for multi-host CORE deployments.

Requires the optional `postgres` extra (psycopg 3). The database is shared by
all scheduler instances; transactions serialize claims and fencing tokens reject
late results from workers whose leases have been superseded.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any, Iterator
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


class PostgresResourceScheduler:
    """Shared multi-host scheduler with transactional claims and fencing leases."""

    def __init__(
        self, dsn: str, *, lease_seconds: int = 120, max_active_per_tenant: int = 2,
        worker_ttl_seconds: int = 90, schema: str = "public",
    ) -> None:
        if (not dsn.strip() or not 1 <= lease_seconds <= 3600
                or max_active_per_tenant < 1 or not 5 <= worker_ttl_seconds <= 3600):
            raise ValueError("DSN and valid scheduler limits are required")
        if not schema.replace("_", "").isalnum():
            raise ValueError("schema must be a simple SQL identifier")
        self.dsn = dsn
        self.schema = schema
        self.lease_seconds = lease_seconds
        self.max_active_per_tenant = max_active_per_tenant
        self.worker_ttl_seconds = worker_ttl_seconds
        self._initialize()

    def _connect(self):
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:
            raise RuntimeError(
                "PostgreSQL scheduling requires the optional dependency: "
                "install 24k-ai-core[postgres]"
            ) from exc
        return psycopg.connect(self.dsn, row_factory=dict_row)

    @contextmanager
    def _transaction(self) -> Iterator[Any]:
        with self._connect() as db:
            with db.transaction():
                yield db

    @contextmanager
    def _connection(self) -> Iterator[Any]:
        with self._connect() as db:
            yield db

    def _table(self, name: str) -> str:
        return f'"{self.schema}"."{name}"'

    def _initialize(self) -> None:
        workers = self._table("resource_workers")
        lock_table = self._table("resource_scheduler_lock")
        requests = self._table("resource_requests")
        leases = self._table("resource_leases")
        events = self._table("resource_events")
        nonces = self._table("resource_worker_nonces")
        results = self._table("resource_results")
        with self._transaction() as db:
            db.execute(f'CREATE SCHEMA IF NOT EXISTS "{self.schema}"')
            db.execute(f"""CREATE TABLE IF NOT EXISTS {lock_table} (
                lock_id SMALLINT PRIMARY KEY CHECK (lock_id = 1)
            )""")
            db.execute(f"INSERT INTO {lock_table}(lock_id) VALUES(1) ON CONFLICT DO NOTHING")
            db.execute(f"""CREATE TABLE IF NOT EXISTS {workers} (
                worker_id TEXT PRIMARY KEY, payload TEXT NOT NULL, updated_at DOUBLE PRECISION NOT NULL
            )""")
            db.execute(f"""CREATE TABLE IF NOT EXISTS {requests} (
                request_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, payload TEXT NOT NULL,
                state TEXT NOT NULL CHECK (state IN
                  ('queued','running','completed','failed','cancelled')),
                attempt INTEGER NOT NULL DEFAULT 0 CHECK (attempt >= 0),
                fence BIGINT NOT NULL DEFAULT 0 CHECK (fence >= 0),
                created_at DOUBLE PRECISION NOT NULL
            )""")
            db.execute(f"""CREATE INDEX IF NOT EXISTS resource_requests_queue
                ON {requests}(state, created_at, request_id)""")
            db.execute(f"""CREATE TABLE IF NOT EXISTS {leases} (
                lease_id TEXT PRIMARY KEY,
                request_id TEXT NOT NULL UNIQUE REFERENCES {requests}(request_id),
                tenant_id TEXT NOT NULL, worker_id TEXT NOT NULL,
                memory_mb BIGINT NOT NULL, ram_mb BIGINT NOT NULL, vram_mb BIGINT NOT NULL,
                expires_at DOUBLE PRECISION NOT NULL, attempt INTEGER NOT NULL,
                fencing_token BIGINT NOT NULL
            )""")
            db.execute(f"""CREATE INDEX IF NOT EXISTS resource_leases_worker
                ON {leases}(worker_id, expires_at)""")
            db.execute(f"""CREATE TABLE IF NOT EXISTS {events} (
                event_id TEXT PRIMARY KEY, request_id TEXT NOT NULL,
                event_type TEXT NOT NULL, worker_id TEXT, fencing_token BIGINT NOT NULL,
                occurred_at DOUBLE PRECISION NOT NULL, detail TEXT
            )""")
            db.execute(f"""CREATE TABLE IF NOT EXISTS {nonces} (
                worker_id TEXT NOT NULL, nonce TEXT NOT NULL,
                expires_at BIGINT NOT NULL, PRIMARY KEY(worker_id, nonce)
            )""")
            db.execute(f"CREATE INDEX IF NOT EXISTS resource_worker_nonces_expiry ON {nonces}(expires_at)")
            db.execute(f"""CREATE TABLE IF NOT EXISTS {results} (
                request_id TEXT PRIMARY KEY REFERENCES {requests}(request_id),
                tenant_id TEXT NOT NULL, result_refs TEXT NOT NULL,
                metadata TEXT NOT NULL, created_at DOUBLE PRECISION NOT NULL
            )""")
            db.execute(f"CREATE INDEX IF NOT EXISTS resource_results_tenant ON {results}(tenant_id,created_at)")

    @staticmethod
    def _worker(row: dict[str, Any]) -> WorkerCapacity:
        value = json.loads(row["payload"])
        value["capabilities"] = frozenset(value["capabilities"])
        return WorkerCapacity(**value)

    @staticmethod
    def _lease(row: dict[str, Any]) -> DurableResourceLease:
        return DurableResourceLease(
            lease_id=row["lease_id"], request_id=row["request_id"],
            tenant_id=row["tenant_id"], worker_id=row["worker_id"],
            memory_mb=row["memory_mb"], expires_at=row["expires_at"],
            attempt=row["attempt"], ram_mb=row["ram_mb"], vram_mb=row["vram_mb"],
            fencing_token=row["fencing_token"],
        )

    def _event(
        self, db: Any, request_id: str, kind: str, now: float,
        worker_id: str | None = None, fence: int = 0, detail: str | None = None,
    ) -> None:
        db.execute(
            f"""INSERT INTO {self._table("resource_events")}
            (event_id,request_id,event_type,worker_id,fencing_token,occurred_at,detail)
            VALUES (%s,%s,%s,%s,%s,%s,%s)""",
            (str(uuid4()), request_id, kind, worker_id, fence, now, detail),
        )

    def register_worker(self, worker: WorkerCapacity, *, now: float = 0.0) -> None:
        payload = asdict(worker)
        payload["capabilities"] = sorted(worker.capabilities)
        db_table = self._table("resource_workers")
        with self._transaction() as db:
            db.execute(
                f"""INSERT INTO {db_table}(worker_id,payload,updated_at) VALUES(%s,%s,%s)
                ON CONFLICT(worker_id) DO UPDATE SET payload=EXCLUDED.payload,
                updated_at=EXCLUDED.updated_at""",
                (worker.worker_id, json.dumps(payload, sort_keys=True), now),
            )

    def heartbeat_worker(self, worker_id: str, *, healthy: bool, now: float = 0.0) -> None:
        table = self._table("resource_workers")
        with self._transaction() as db:
            row = db.execute(
                f"SELECT payload FROM {table} WHERE worker_id=%s FOR UPDATE", (worker_id,)
            ).fetchone()
            if row is None:
                raise KeyError("worker not registered")
            value = json.loads(row["payload"])
            value["healthy"] = healthy
            db.execute(
                f"UPDATE {table} SET payload=%s,updated_at=%s WHERE worker_id=%s",
                (json.dumps(value, sort_keys=True), now, worker_id),
            )

    def submit(self, request: ResourceRequest) -> None:
        """Idempotent by request ID so an outbox retry cannot duplicate work."""
        table = self._table("resource_requests")
        payload = _request_json(request)
        with self._transaction() as db:
            inserted = db.execute(
                f"""INSERT INTO {table}
                (request_id,tenant_id,payload,state,attempt,fence,created_at)
                VALUES(%s,%s,%s,'queued',0,0,%s)
                ON CONFLICT(request_id) DO NOTHING RETURNING request_id""",
                (request.request_id, request.tenant_id, payload, request.submitted_at),
            ).fetchone()
            if inserted is not None:
                return
            existing = db.execute(
                f"SELECT tenant_id,payload FROM {table} WHERE request_id=%s",
                (request.request_id,),
            ).fetchone()
            if (existing is None or existing["tenant_id"] != request.tenant_id
                    or existing["payload"] != payload):
                raise ValueError("request ID already exists with a different task contract")

    def _recover_expired(self, db: Any, now: float) -> None:
        leases, requests = self._table("resource_leases"), self._table("resource_requests")
        rows = db.execute(
            f"""SELECT l.*,r.payload FROM {leases} l
            JOIN {requests} r USING(request_id) WHERE l.expires_at<=%s FOR UPDATE OF l,r""",
            (now,),
        ).fetchall()
        for row in rows:
            request = _request_from_json(row["payload"])
            attempt = row["attempt"] + 1
            state = "failed" if attempt >= request.max_attempts else "queued"
            db.execute(
                f"UPDATE {requests} SET state=%s,attempt=%s WHERE request_id=%s",
                (state, attempt, request.request_id),
            )
            db.execute(f"DELETE FROM {leases} WHERE lease_id=%s", (row["lease_id"],))
            self._event(db, request.request_id, "lease.expired", now,
                        row["worker_id"], row["fencing_token"], state)

    def schedule(self, *, now: float, worker_id: str | None = None) -> tuple[DurableResourceLease, ...]:
        workers_table = self._table("resource_workers")
        requests_table = self._table("resource_requests")
        leases_table = self._table("resource_leases")
        allocated: list[DurableResourceLease] = []
        with self._transaction() as db:
            db.execute(f"SELECT lock_id FROM {self._table('resource_scheduler_lock')} WHERE lock_id=1 FOR UPDATE")
            self._recover_expired(db, now)
            worker_rows = db.execute(
                f"SELECT payload,updated_at FROM {workers_table} ORDER BY worker_id"
            ).fetchall()
            # A worker that stopped heartbeating must not receive new work.
            # Existing leases remain fenced and expire through normal recovery.
            workers = [
                self._worker(row) for row in worker_rows
                if 0 <= now - float(row["updated_at"]) <= self.worker_ttl_seconds
            ]
            active = db.execute(
                f"SELECT * FROM {leases_table} WHERE expires_at>%s FOR UPDATE", (now,)
            ).fetchall()
            active_by_worker: dict[str, list[dict[str, Any]]] = {}
            active_by_tenant: dict[str, int] = {}
            for lease in active:
                active_by_worker.setdefault(lease["worker_id"], []).append(lease)
                tenant = lease["tenant_id"]
                active_by_tenant[tenant] = active_by_tenant.get(tenant, 0) + 1
            queued = db.execute(
                f"SELECT * FROM {requests_table} WHERE state='queued' ORDER BY created_at,request_id FOR UPDATE"
            ).fetchall()
            queued.sort(key=lambda row: (
                -_request_from_json(row["payload"]).priority, row["created_at"], row["request_id"]
            ))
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
                    remaining = (
                        worker.ram_capacity_mb-used_ram-request.minimum_ram_mb
                        + worker.vram_capacity_mb-used_vram-request.minimum_vram_mb
                        + worker.memory_mb-used_mem-request.memory_mb
                    )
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
                    f"""INSERT INTO {leases_table}
                    (lease_id,request_id,tenant_id,worker_id,memory_mb,ram_mb,vram_mb,
                     expires_at,attempt,fencing_token) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                    (lease.lease_id, lease.request_id, lease.tenant_id, lease.worker_id,
                     lease.memory_mb, lease.ram_mb, lease.vram_mb, lease.expires_at,
                     lease.attempt, lease.fencing_token),
                )
                db.execute(
                    f"UPDATE {requests_table} SET state='running',fence=%s WHERE request_id=%s",
                    (fence, request.request_id),
                )
                self._event(db, request.request_id, "lease.issued", now, worker.worker_id, fence)
                allocated.append(lease)
                active_by_worker.setdefault(worker.worker_id, []).append({
                    "ram_mb": lease.ram_mb, "vram_mb": lease.vram_mb,
                    "memory_mb": lease.memory_mb,
                })
                active_by_tenant[request.tenant_id] = active_by_tenant.get(request.tenant_id, 0)+1
        return tuple(allocated)

    def _owned(
        self, db: Any, lease_id: str, tenant_id: str, worker_id: str,
        fencing_token: int, now: float,
    ) -> dict[str, Any]:
        row = db.execute(
            f"""SELECT * FROM {self._table("resource_leases")}
            WHERE lease_id=%s AND tenant_id=%s AND worker_id=%s
            AND fencing_token=%s AND expires_at>%s FOR UPDATE""",
            (lease_id, tenant_id, worker_id, fencing_token, now),
        ).fetchone()
        if row is None:
            raise LookupError("lease expired, superseded, or not owned by worker")
        return row

    def renew(
        self, lease_id: str, *, tenant_id: str, worker_id: str,
        fencing_token: int, now: float,
    ) -> DurableResourceLease:
        with self._transaction() as db:
            self._owned(db, lease_id, tenant_id, worker_id, fencing_token, now)
            expiry = now + self.lease_seconds
            db.execute(
                f"UPDATE {self._table('resource_leases')} SET expires_at=%s WHERE lease_id=%s",
                (expiry, lease_id),
            )
            row = db.execute(
                f"SELECT * FROM {self._table('resource_leases')} WHERE lease_id=%s",
                (lease_id,),
            ).fetchone()
            return self._lease(row)

    def complete(
        self, lease_id: str, *, tenant_id: str, worker_id: str,
        fencing_token: int, now: float, result_refs: tuple[str, ...] = (),
        metadata: dict | None = None,
    ) -> None:
        with self._transaction() as db:
            row = self._owned(db, lease_id, tenant_id, worker_id, fencing_token, now)
            db.execute(
                f"UPDATE {self._table('resource_requests')} SET state='completed' WHERE request_id=%s",
                (row["request_id"],),
            )
            db.execute(f"DELETE FROM {self._table('resource_leases')} WHERE lease_id=%s", (lease_id,))
            normalized_refs = tuple(result_refs)
            if not normalized_refs:
                raise ValueError("completed resource requests require at least one result reference")
            detail = json.dumps({"result_refs": list(normalized_refs), "metadata": metadata or {}}, sort_keys=True)
            db.execute(
                f"""INSERT INTO {self._table("resource_results")}
                (request_id,tenant_id,result_refs,metadata,created_at)
                VALUES(%s,%s,%s,%s,%s)""",
                (row["request_id"], tenant_id, json.dumps(normalized_refs), 
                 json.dumps(metadata or {}, sort_keys=True), now),
            )
            self._event(db, row["request_id"], "request.completed", now, worker_id, fencing_token, detail)

    def fail(
        self, lease_id: str, *, tenant_id: str, worker_id: str,
        fencing_token: int, now: float, retryable: bool = True,
    ) -> None:
        with self._transaction() as db:
            row = self._owned(db, lease_id, tenant_id, worker_id, fencing_token, now)
            request_row = db.execute(
                f"SELECT payload FROM {self._table('resource_requests')} WHERE request_id=%s",
                (row["request_id"],),
            ).fetchone()
            request = _request_from_json(request_row["payload"])
            attempt = row["attempt"] + 1
            state = "queued" if retryable and attempt < request.max_attempts else "failed"
            db.execute(
                f"UPDATE {self._table('resource_requests')} SET state=%s,attempt=%s WHERE request_id=%s",
                (state, attempt, row["request_id"]),
            )
            db.execute(f"DELETE FROM {self._table('resource_leases')} WHERE lease_id=%s", (lease_id,))
            self._event(db, row["request_id"], "request.failed", now,
                        worker_id, fencing_token, state)

    def release(
        self, lease_id: str, *, tenant_id: str, worker_id: str,
        fencing_token: int, now: float,
    ) -> None:
        with self._transaction() as db:
            row = self._owned(db, lease_id, tenant_id, worker_id, fencing_token, now)
            db.execute(
                f"UPDATE {self._table('resource_requests')} SET state='cancelled' WHERE request_id=%s",
                (row["request_id"],),
            )
            db.execute(f"DELETE FROM {self._table('resource_leases')} WHERE lease_id=%s", (lease_id,))
            self._event(db, row["request_id"], "request.cancelled", now, worker_id, fencing_token)


    def get_request(self, request_id: str) -> ResourceRequest:
        """Return the persisted task contract for an internally claimed lease."""
        table = self._table("resource_requests")
        with self._connection() as db:
            row = db.execute(
                f"SELECT payload,state FROM {table} WHERE request_id=%s",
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
                f"""SELECT r.payload FROM {self._table("resource_requests")} r
                JOIN {self._table("resource_leases")} l USING(request_id)
                WHERE l.lease_id=%s AND l.worker_id=%s AND l.fencing_token=%s
                AND l.expires_at>%s AND r.state='running'""",
                (lease_id, worker_id, fencing_token, now),
            ).fetchone()
            if row is None:
                raise LookupError("task is not available through this active worker lease")
            return _request_from_json(row["payload"])



    def get_status(self, request_id: str, *, tenant_id: str) -> str:
        """Read a task state only inside its owning tenant scope."""
        with self._connection() as db:
            row = db.execute(
                f"SELECT state FROM {self._table('resource_requests')} "
                "WHERE request_id=%s AND tenant_id=%s",
                (request_id, tenant_id),
            ).fetchone()
            if row is None:
                raise LookupError("resource task unavailable")
            return str(row["state"])

    def get_result(
        self, request_id: str, *, tenant_id: str,
    ) -> dict[str, Any]:
        """Return persisted output references only to the owning tenant."""
        with self._connection() as db:
            row = db.execute(
                f"""SELECT result_refs,metadata,created_at FROM {self._table("resource_results")}
                WHERE request_id=%s AND tenant_id=%s""",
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

    def failed_requests(self) -> tuple[ResourceRequest, ...]:
        with self._connection() as db:
            rows = db.execute(
                f"SELECT payload FROM {self._table('resource_requests')} "
                "WHERE state='failed' ORDER BY request_id"
            ).fetchall()
            return tuple(_request_from_json(row["payload"]) for row in rows)

    def consume(self, worker_id: str, nonce: str, expires_at: int, now: int) -> bool:
        """Atomically persist a signed-message nonce; safe across CORE hosts."""
        if not worker_id or not nonce or expires_at <= now:
            return False
        with self._transaction() as db:
            table = self._table("resource_worker_nonces")
            db.execute(f"DELETE FROM {table} WHERE expires_at<=%s", (now,))
            row = db.execute(
                f"""INSERT INTO {table}(worker_id,nonce,expires_at)
                VALUES(%s,%s,%s) ON CONFLICT(worker_id,nonce) DO NOTHING
                RETURNING nonce""",
                (worker_id, nonce, expires_at),
            ).fetchone()
            return row is not None

    def snapshot(self, *, now: float) -> dict[str, int]:
        with self._transaction() as db:
            db.execute(
                f"SELECT lock_id FROM {self._table('resource_scheduler_lock')} "
                "WHERE lock_id=1 FOR UPDATE"
            )
            self._recover_expired(db, now)
            counts = {row["state"]: row["count"] for row in db.execute(
                f"SELECT state,COUNT(*) AS count FROM {self._table('resource_requests')} GROUP BY state"
            ).fetchall()}
            workers = [self._worker(row) for row in db.execute(
                f"SELECT payload FROM {self._table('resource_workers')}"
            ).fetchall()]
            active = db.execute(
                f"SELECT COUNT(*) AS count FROM {self._table('resource_leases')} WHERE expires_at>%s",
                (now,),
            ).fetchone()["count"]
            return {
                "queued": counts.get("queued", 0), "active_leases": active,
                "healthy_workers": sum(worker.healthy for worker in workers),
                "registered_workers": len(workers), "failed": counts.get("failed", 0),
                "completed": counts.get("completed", 0),
            }
