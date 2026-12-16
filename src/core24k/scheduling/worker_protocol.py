"""Authenticated, replay-resistant wire contracts for remote CORE workers.

This module defines the transport-neutral protocol. HTTP/gRPC/WebSocket adapters
must carry these signed envelopes unchanged and must never trust worker identity
or tenant scope from unsigned transport headers.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import time
from pathlib import Path
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Mapping, Protocol


PROTOCOL_VERSION = 1
_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_ASSET_REF = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,255}$")


class WorkerProtocolError(ValueError):
    """Malformed, unauthenticated, stale, or replayed worker message."""


class WorkerMessageKind(str, Enum):
    HELLO = "worker.hello"
    WORKER_CLAIM = "worker.claim"
    LEASE_ASSIGN = "lease.assign"
    HEARTBEAT = "worker.heartbeat"
    LEASE_ACCEPTED = "lease.accepted"
    LEASE_RENEW = "lease.renew"
    LEASE_COMPLETED = "lease.completed"
    LEASE_FAILED = "lease.failed"
    WORKER_DRAIN = "worker.drain"
    SERVER_ACK = "server.ack"


class NonceStore(Protocol):
    def consume(self, worker_id: str, nonce: str, expires_at: int, now: int) -> bool:
        """Atomically store a nonce once; return False when it was already used."""
        ...


@dataclass(frozen=True)
class WorkerEnvelope:
    version: int
    message_id: str
    worker_id: str
    kind: WorkerMessageKind
    issued_at: int
    nonce: str
    payload: Mapping[str, Any]
    signature: str

    def unsigned_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "message_id": self.message_id,
            "worker_id": self.worker_id,
            "kind": self.kind.value,
            "issued_at": self.issued_at,
            "nonce": self.nonce,
            "payload": dict(self.payload),
        }


@dataclass(frozen=True)
class WorkerHello:
    device: str
    architecture: str
    platform: str
    logical_cpu_count: int
    available_ram_mb: int
    available_vram_mb: int
    max_concurrent: int
    capabilities: tuple[str, ...]
    protocol_versions: tuple[int, ...] = (PROTOCOL_VERSION,)

    def __post_init__(self) -> None:
        if self.device not in {"cpu", "cuda", "mps"}:
            raise ValueError("unsupported worker device")
        if min(self.logical_cpu_count, self.available_ram_mb,
               self.available_vram_mb) < 0 or self.max_concurrent < 1:
            raise ValueError("invalid worker resource declaration")
        if not self.architecture.strip() or not self.platform.strip():
            raise ValueError("platform and architecture are required")
        if not self.protocol_versions or PROTOCOL_VERSION not in self.protocol_versions:
            raise ValueError("worker does not support this protocol version")
        if len(set(self.capabilities)) != len(self.capabilities) or any(
            not _IDENTIFIER.fullmatch(item) for item in self.capabilities
        ):
            raise ValueError("capabilities must be unique normalized identifiers")


@dataclass(frozen=True)
class LeaseCommand:
    lease_id: str
    request_id: str
    tenant_id: str
    fencing_token: int
    expires_at: int
    operation: str
    input_refs: tuple[str, ...]
    parameters: Mapping[str, Any]

    def __post_init__(self) -> None:
        for name, value in (("lease_id", self.lease_id), ("request_id", self.request_id),
                            ("tenant_id", self.tenant_id), ("operation", self.operation)):
            if not _IDENTIFIER.fullmatch(value):
                raise ValueError(f"{name} must be a normalized identifier")
        if self.fencing_token < 1 or self.expires_at <= 0:
            raise ValueError("lease fencing token and expiry must be positive")
        if any(not _ASSET_REF.fullmatch(item) for item in self.input_refs):
            raise ValueError("input references must be opaque asset identifiers")


@dataclass(frozen=True)
class LeaseHeartbeat:
    lease_id: str
    fencing_token: int
    progress: float
    detail_code: str = "running"

    def __post_init__(self) -> None:
        if not _IDENTIFIER.fullmatch(self.lease_id) or self.fencing_token < 1:
            raise ValueError("invalid lease heartbeat identity")
        if not 0.0 <= self.progress <= 1.0:
            raise ValueError("progress must be between 0 and 1")
        if not re.fullmatch(r"[a-z0-9_.-]{1,64}", self.detail_code):
            raise ValueError("detail_code must be a sanitized identifier")


@dataclass(frozen=True)
class LeaseCompletion:
    lease_id: str
    fencing_token: int
    result_refs: tuple[str, ...]
    metadata: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not _IDENTIFIER.fullmatch(self.lease_id) or self.fencing_token < 1:
            raise ValueError("invalid completion lease identity")
        if not self.result_refs or any(not _ASSET_REF.fullmatch(x) for x in self.result_refs):
            raise ValueError("completion requires opaque result asset references")


@dataclass(frozen=True)
class LeaseFailure:
    lease_id: str
    fencing_token: int
    error_code: str
    retryable: bool

    def __post_init__(self) -> None:
        if not _IDENTIFIER.fullmatch(self.lease_id) or self.fencing_token < 1:
            raise ValueError("invalid failure lease identity")
        if not re.fullmatch(r"[a-z0-9_.-]{1,96}", self.error_code):
            raise ValueError("error_code must be a sanitized identifier")



class SQLiteNonceStore:
    """Process-safe persistent nonce store for remote workers and local control planes."""

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = str(Path(database_path).expanduser())
        if self.database_path == ":memory:":
            raise ValueError("nonce replay protection requires file-backed SQLite")
        Path(self.database_path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.database_path, timeout=30) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS worker_protocol_nonces (
                worker_id TEXT NOT NULL, nonce TEXT NOT NULL, expires_at INTEGER NOT NULL,
                PRIMARY KEY(worker_id, nonce)
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS worker_protocol_nonce_expiry "
                       "ON worker_protocol_nonces(expires_at)")

    def consume(self, worker_id: str, nonce: str, expires_at: int, now: int) -> bool:
        if not worker_id or not nonce or expires_at <= now:
            return False
        with sqlite3.connect(self.database_path, timeout=30, isolation_level=None) as db:
            db.execute("PRAGMA busy_timeout=30000")
            db.execute("BEGIN IMMEDIATE")
            try:
                db.execute("DELETE FROM worker_protocol_nonces WHERE expires_at<=?", (now,))
                cursor = db.execute(
                    "INSERT OR IGNORE INTO worker_protocol_nonces(worker_id,nonce,expires_at) "
                    "VALUES(?,?,?)",
                    (worker_id, nonce, expires_at),
                )
                accepted = cursor.rowcount == 1
                db.commit()
                return accepted
            except Exception:
                db.rollback()
                raise


def _canonical(value: Mapping[str, Any]) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise WorkerProtocolError("message payload is not canonical JSON data") from exc


def sign_worker_message(
    *, worker_id: str, kind: WorkerMessageKind, payload: Mapping[str, Any],
    secret: bytes, now: int | None = None, nonce: str | None = None,
) -> WorkerEnvelope:
    """Create an HMAC-SHA256 authenticated worker envelope."""
    if not _IDENTIFIER.fullmatch(worker_id) or len(secret) < 32:
        raise ValueError("worker_id and a secret of at least 256 bits are required")
    issued_at = int(time.time()) if now is None else now
    nonce_value = secrets.token_urlsafe(24) if nonce is None else nonce
    message_id = secrets.token_urlsafe(18)
    unsigned = {
        "version": PROTOCOL_VERSION, "message_id": message_id,
        "worker_id": worker_id, "kind": kind.value, "issued_at": issued_at,
        "nonce": nonce_value, "payload": dict(payload),
    }
    signature = hmac.new(secret, _canonical(unsigned), hashlib.sha256).hexdigest()
    return WorkerEnvelope(
        PROTOCOL_VERSION, message_id, worker_id, kind, issued_at,
        nonce_value, dict(payload), signature,
    )


def verify_worker_message(
    envelope: WorkerEnvelope, *, secret: bytes, nonce_store: NonceStore,
    now: int | None = None, max_clock_skew_seconds: int = 60,
) -> None:
    """Verify signature, protocol version, clock window and persistent replay nonce."""
    current = int(time.time()) if now is None else now
    if len(secret) < 32 or max_clock_skew_seconds < 1:
        raise ValueError("invalid verifier configuration")
    if envelope.version != PROTOCOL_VERSION:
        raise WorkerProtocolError("unsupported worker protocol version")
    if not _IDENTIFIER.fullmatch(envelope.worker_id):
        raise WorkerProtocolError("invalid worker identity")
    if abs(current - envelope.issued_at) > max_clock_skew_seconds:
        raise WorkerProtocolError("worker message is outside the accepted clock window")
    if not re.fullmatch(r"[A-Za-z0-9_-]{16,128}", envelope.nonce):
        raise WorkerProtocolError("invalid worker message nonce")
    expected = hmac.new(secret, _canonical(envelope.unsigned_dict()), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, envelope.signature):
        raise WorkerProtocolError("worker message signature is invalid")
    expires_at = envelope.issued_at + max_clock_skew_seconds
    if not nonce_store.consume(envelope.worker_id, envelope.nonce, expires_at, current):
        raise WorkerProtocolError("worker message replay detected")


def envelope_to_dict(envelope: WorkerEnvelope) -> dict[str, Any]:
    """Serialize an envelope for a transport adapter."""
    value = envelope.unsigned_dict()
    value["signature"] = envelope.signature
    return value


def envelope_from_dict(value: Mapping[str, Any]) -> WorkerEnvelope:
    """Parse untrusted transport data into a strictly typed envelope."""
    try:
        if set(value) != {"version", "message_id", "worker_id", "kind",
                          "issued_at", "nonce", "payload", "signature"}:
            raise WorkerProtocolError("worker envelope has unexpected or missing fields")
        payload = value["payload"]
        if not isinstance(payload, Mapping):
            raise WorkerProtocolError("worker payload must be an object")
        return WorkerEnvelope(
            version=int(value["version"]),
            message_id=str(value["message_id"]),
            worker_id=str(value["worker_id"]),
            kind=WorkerMessageKind(value["kind"]),
            issued_at=int(value["issued_at"]),
            nonce=str(value["nonce"]),
            payload=dict(payload),
            signature=str(value["signature"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, WorkerProtocolError):
            raise
        raise WorkerProtocolError("malformed worker envelope") from exc
