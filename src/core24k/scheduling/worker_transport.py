"""FastAPI transport adapter for the authenticated remote-worker protocol.

The adapter is optional and imported lazily, so the CORE scheduling package
remains usable without the API extra. Deploy behind TLS; HMAC authenticates
worker messages independently of transport-level client identity.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from typing import Any, Callable, Mapping, Protocol

try:
    from starlette.requests import Request
except ImportError:  # API dependencies are optional until the router is constructed.
    Request = Any  # type: ignore[misc,assignment]

from core24k.scheduling.resources import ResourceRequest, WorkerCapacity
from core24k.scheduling.worker_protocol import (
    LeaseCommand, LeaseCompletion, LeaseFailure, LeaseHeartbeat, WorkerHello,
    WorkerMessageKind, WorkerProtocolError, envelope_from_dict,
    envelope_to_dict, sign_worker_message, verify_worker_message, NonceStore,
)


class WorkerLease(Protocol):
    lease_id: str
    request_id: str
    tenant_id: str
    worker_id: str
    expires_at: float
    fencing_token: int


class WorkerTransportScheduler(Protocol):
    def submit(self, request: ResourceRequest) -> None: ...
    def get_status(self, request_id: str, *, tenant_id: str) -> str: ...
    def get_result(self, request_id: str, *, tenant_id: str) -> dict[str, Any]: ...
    def register_worker(self, worker: WorkerCapacity, *, now: float = ...) -> None: ...
    def schedule(self, *, now: float, worker_id: str | None = None) -> tuple[WorkerLease, ...]: ...
    def get_request_for_lease(
        self, lease_id: str, *, worker_id: str, fencing_token: int, now: float,
    ) -> ResourceRequest: ...
    def heartbeat_worker(self, worker_id: str, *, healthy: bool, now: float = ...) -> None: ...
    def renew(self, lease_id: str, *, tenant_id: str, worker_id: str,
              fencing_token: int, now: float) -> WorkerLease: ...
    def complete(self, lease_id: str, *, tenant_id: str, worker_id: str,
                 fencing_token: int, now: float, result_refs: tuple[str, ...] = (),
                 metadata: Mapping[str, Any] | None = None) -> None: ...
    def fail(self, lease_id: str, *, tenant_id: str, worker_id: str,
             fencing_token: int, now: float, retryable: bool = True) -> None: ...


class WorkerSecretResolver(Protocol):
    def __call__(self, worker_id: str) -> bytes: ...


def _worker_hello(payload: Mapping[str, Any]) -> WorkerHello:
    value = dict(payload)
    if "capabilities" in value:
        value["capabilities"] = tuple(value["capabilities"])
    if "protocol_versions" in value:
        value["protocol_versions"] = tuple(value["protocol_versions"])
    return WorkerHello(**value)


def _register_capacity(
    scheduler: WorkerTransportScheduler, worker_id: str, hello: WorkerHello, now: int,
) -> None:
    memory = hello.available_vram_mb if hello.device == "cuda" else hello.available_ram_mb
    scheduler.register_worker(WorkerCapacity(
        worker_id=worker_id, device=hello.device, memory_mb=memory,
        max_concurrent=hello.max_concurrent,
        capabilities=frozenset(hello.capabilities), healthy=True,
        available_ram_mb=hello.available_ram_mb,
        available_vram_mb=hello.available_vram_mb,
    ), now=float(now))


def create_worker_router(
    scheduler: WorkerTransportScheduler,
    secret_resolver: WorkerSecretResolver,
    nonce_store: NonceStore,
    *,
    clock: Callable[[], float] = time.time,
    max_body_bytes: int = 1_048_576,
) -> Any:
    """Create the internal worker-message router; mount it only on a private API."""
    try:
        from fastapi import APIRouter, HTTPException
    except ImportError as exc:
        raise RuntimeError("worker HTTP transport requires the optional 'api' dependencies") from exc
    if max_body_bytes < 1024:
        raise ValueError("max_body_bytes must be at least 1024")
    router = APIRouter()

    @router.post("/internal/workers/messages")
    async def receive_worker_message(request: Request) -> dict[str, Any]:
        raw = await request.body()
        if len(raw) > max_body_bytes:
            raise HTTPException(status_code=413, detail="worker message too large")
        try:
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise WorkerProtocolError("worker envelope must be an object")
            envelope = envelope_from_dict(value)
            secret = secret_resolver(envelope.worker_id)
            if not isinstance(secret, bytes) or len(secret) < 32:
                raise WorkerProtocolError("worker credential unavailable")
            now = int(clock())
            verify_worker_message(
                envelope, secret=secret, nonce_store=nonce_store, now=now,
            )
            payload = dict(envelope.payload)
            kind = envelope.kind
            result: dict[str, Any] = {"accepted": True, "kind": kind.value}

            if kind in (WorkerMessageKind.HELLO, WorkerMessageKind.HEARTBEAT):
                hello = _worker_hello(payload)
                _register_capacity(scheduler, envelope.worker_id, hello, now)
                result["worker_id"] = envelope.worker_id
                result["device"] = hello.device
            elif kind in (WorkerMessageKind.LEASE_ACCEPTED, WorkerMessageKind.LEASE_RENEW):
                heartbeat = LeaseHeartbeat(
                    lease_id=str(payload["lease_id"]),
                    fencing_token=int(payload["fencing_token"]),
                    progress=float(payload.get("progress", 0.0)),
                    detail_code=str(payload.get("detail_code", "accepted")),
                )
                lease = scheduler.renew(
                    heartbeat.lease_id, tenant_id=str(payload["tenant_id"]),
                    worker_id=envelope.worker_id,
                    fencing_token=heartbeat.fencing_token, now=float(now),
                )
                result.update({"lease_id": lease.lease_id, "expires_at": lease.expires_at,
                               "fencing_token": lease.fencing_token})
            elif kind == WorkerMessageKind.LEASE_COMPLETED:
                completion = LeaseCompletion(
                    lease_id=str(payload["lease_id"]),
                    fencing_token=int(payload["fencing_token"]),
                    result_refs=tuple(payload["result_refs"]),
                    metadata=payload.get("metadata", {}),
                )
                scheduler.complete(
                    completion.lease_id, tenant_id=str(payload["tenant_id"]),
                    worker_id=envelope.worker_id,
                    fencing_token=completion.fencing_token, now=float(now),
                    result_refs=completion.result_refs, metadata=dict(completion.metadata),
                )
                result["lease_id"] = completion.lease_id
            elif kind == WorkerMessageKind.LEASE_FAILED:
                failure = LeaseFailure(
                    lease_id=str(payload["lease_id"]),
                    fencing_token=int(payload["fencing_token"]),
                    error_code=str(payload["error_code"]),
                    retryable=bool(payload["retryable"]),
                )
                scheduler.fail(
                    failure.lease_id, tenant_id=str(payload["tenant_id"]),
                    worker_id=envelope.worker_id,
                    fencing_token=failure.fencing_token, now=float(now),
                    retryable=failure.retryable,
                )
                result["lease_id"] = failure.lease_id
            elif kind == WorkerMessageKind.WORKER_DRAIN:
                if payload:
                    raise WorkerProtocolError("worker.drain payload must be empty")
                scheduler.heartbeat_worker(envelope.worker_id, healthy=False, now=float(now))
                result["worker_id"] = envelope.worker_id
            else:
                raise WorkerProtocolError("unsupported worker message kind")

            acknowledgement = sign_worker_message(
                worker_id=envelope.worker_id, kind=WorkerMessageKind.SERVER_ACK,
                payload={"acknowledged_message_id": envelope.message_id,
                         "server_time": now, "result": result},
                secret=secret, now=now,
            )
            return envelope_to_dict(acknowledgement)
        except HTTPException:
            raise
        except (WorkerProtocolError, KeyError, TypeError, ValueError, LookupError) as exc:
            raise HTTPException(status_code=401, detail="worker message rejected") from exc


    @router.post("/internal/workers/claim")
    async def claim_worker_tasks(request: Request) -> dict[str, Any]:
        raw = await request.body()
        if len(raw) > max_body_bytes:
            raise HTTPException(status_code=413, detail="worker message too large")
        try:
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise WorkerProtocolError("worker envelope must be an object")
            envelope = envelope_from_dict(value)
            secret = secret_resolver(envelope.worker_id)
            if not isinstance(secret, bytes) or len(secret) < 32:
                raise WorkerProtocolError("worker credential unavailable")
            now = int(clock())
            verify_worker_message(
                envelope, secret=secret, nonce_store=nonce_store, now=now,
            )
            if envelope.kind is not WorkerMessageKind.WORKER_CLAIM or envelope.payload:
                raise WorkerProtocolError("claim endpoint accepts only an empty worker.claim message")

            leases = scheduler.schedule(now=float(now), worker_id=envelope.worker_id)
            assignments: list[dict[str, Any]] = []
            for lease in leases:
                task = scheduler.get_request_for_lease(
                    lease.lease_id, worker_id=envelope.worker_id,
                    fencing_token=lease.fencing_token, now=float(now),
                )
                command = LeaseCommand(
                    lease_id=lease.lease_id,
                    request_id=lease.request_id,
                    tenant_id=lease.tenant_id,
                    fencing_token=lease.fencing_token,
                    expires_at=int(lease.expires_at),
                    operation=task.operation,
                    input_refs=task.input_refs,
                    parameters=task.parameters,
                )
                assignment = sign_worker_message(
                    worker_id=envelope.worker_id,
                    kind=WorkerMessageKind.LEASE_ASSIGN,
                    payload=asdict(command),
                    secret=secret,
                    now=now,
                )
                assignments.append(envelope_to_dict(assignment))

            acknowledgement = sign_worker_message(
                worker_id=envelope.worker_id,
                kind=WorkerMessageKind.SERVER_ACK,
                payload={
                    "acknowledged_message_id": envelope.message_id,
                    "server_time": now,
                    "assignments": assignments,
                },
                secret=secret,
                now=now,
            )
            return envelope_to_dict(acknowledgement)
        except HTTPException:
            raise
        except (WorkerProtocolError, KeyError, TypeError, ValueError, LookupError) as exc:
            raise HTTPException(status_code=401, detail="worker claim rejected") from exc

    return router
