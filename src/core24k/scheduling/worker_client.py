"""Remote worker client for polling, lease control and authenticated results."""
from __future__ import annotations

import json
import ssl
import time
from dataclasses import asdict
from typing import Any, Mapping, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request as URLRequest, urlopen

from core24k.scheduling.worker_protocol import (
    LeaseCommand, LeaseCompletion, LeaseFailure, LeaseHeartbeat, NonceStore,
    WorkerEnvelope, WorkerHello, WorkerMessageKind, WorkerProtocolError,
    envelope_from_dict, sign_worker_message, verify_worker_message,
)


class WorkerHTTPTransport(Protocol):
    def post_json(self, path: str, payload: Mapping[str, Any]) -> Mapping[str, Any]: ...


class UrllibWorkerTransport:
    """Small standard-library HTTPS transport; TLS verification stays enabled."""

    def __init__(self, base_url: str, *, timeout_seconds: float = 30.0) -> None:
        parsed = urlparse(base_url)
        local_http = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        if parsed.scheme != "https" and not (parsed.scheme == "http" and local_http):
            raise ValueError("remote worker transport requires HTTPS")
        if not parsed.netloc or not 1 <= timeout_seconds <= 300:
            raise ValueError("valid base URL and bounded timeout are required")
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._ssl_context = ssl.create_default_context()

    def post_json(self, path: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        if not path.startswith("/") or path.startswith("//"):
            raise ValueError("transport path must be absolute and local to the configured host")
        body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        request = URLRequest(
            self.base_url + path, data=body, method="POST",
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        try:
            with urlopen(request, timeout=self.timeout_seconds,
                         context=self._ssl_context) as response:
                decoded = json.loads(response.read(1_048_577))
        except HTTPError as exc:
            raise WorkerProtocolError(f"worker API rejected request ({exc.code})") from exc
        except (URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise WorkerProtocolError("worker API transport failed") from exc
        if not isinstance(decoded, dict):
            raise WorkerProtocolError("worker API returned a malformed response")
        return decoded


class RemoteWorkerClient:
    """Authenticated worker-side API client with durable server-message replay checks."""

    def __init__(
        self, worker_id: str, secret: bytes, transport: WorkerHTTPTransport,
        response_nonce_store: NonceStore, *,
        clock=time.time, max_clock_skew_seconds: int = 60,
    ) -> None:
        if not worker_id.strip() or len(secret) < 32:
            raise ValueError("worker identity and a secret of at least 256 bits are required")
        if max_clock_skew_seconds < 1:
            raise ValueError("max_clock_skew_seconds must be positive")
        self.worker_id = worker_id
        self.secret = secret
        self.transport = transport
        self.response_nonce_store = response_nonce_store
        self.clock = clock
        self.max_clock_skew_seconds = max_clock_skew_seconds

    def _send(
        self, path: str, kind: WorkerMessageKind, payload: Mapping[str, Any],
    ) -> tuple[WorkerEnvelope, Mapping[str, Any]]:
        now = int(self.clock())
        outgoing = sign_worker_message(
            worker_id=self.worker_id, kind=kind, payload=payload,
            secret=self.secret, now=now,
        )
        response = self.transport.post_json(path, {
            "version": outgoing.version, "message_id": outgoing.message_id,
            "worker_id": outgoing.worker_id, "kind": outgoing.kind.value,
            "issued_at": outgoing.issued_at, "nonce": outgoing.nonce,
            "payload": dict(outgoing.payload), "signature": outgoing.signature,
        })
        envelope = envelope_from_dict(response)
        verify_worker_message(
            envelope, secret=self.secret, nonce_store=self.response_nonce_store,
            now=now, max_clock_skew_seconds=self.max_clock_skew_seconds,
        )
        if envelope.worker_id != self.worker_id or envelope.kind is not WorkerMessageKind.SERVER_ACK:
            raise WorkerProtocolError("worker API acknowledgement identity or kind is invalid")
        if envelope.payload.get("acknowledged_message_id") != outgoing.message_id:
            raise WorkerProtocolError("worker API acknowledgement does not match the request")
        return envelope, envelope.payload

    def register(self, hello: WorkerHello) -> Mapping[str, Any]:
        _, payload = self._send(
            "/internal/workers/messages", WorkerMessageKind.HELLO, asdict(hello),
        )
        return payload

    def heartbeat(self, hello: WorkerHello) -> Mapping[str, Any]:
        _, payload = self._send(
            "/internal/workers/messages", WorkerMessageKind.HEARTBEAT, asdict(hello),
        )
        return payload

    def claim(self) -> tuple[LeaseCommand, ...]:
        _, acknowledgement = self._send(
            "/internal/workers/claim", WorkerMessageKind.WORKER_CLAIM, {},
        )
        raw_assignments = acknowledgement.get("assignments", [])
        if not isinstance(raw_assignments, list):
            raise WorkerProtocolError("worker claim response has invalid assignments")
        commands: list[LeaseCommand] = []
        now = int(self.clock())
        for raw in raw_assignments:
            if not isinstance(raw, dict):
                raise WorkerProtocolError("worker assignment is malformed")
            envelope = envelope_from_dict(raw)
            verify_worker_message(
                envelope, secret=self.secret, nonce_store=self.response_nonce_store,
                now=now, max_clock_skew_seconds=self.max_clock_skew_seconds,
            )
            if envelope.worker_id != self.worker_id or envelope.kind is not WorkerMessageKind.LEASE_ASSIGN:
                raise WorkerProtocolError("worker assignment identity or kind is invalid")
            value = dict(envelope.payload)
            value["input_refs"] = tuple(value["input_refs"])
            commands.append(LeaseCommand(**value))
        return tuple(commands)

    def accept(self, command: LeaseCommand) -> Mapping[str, Any]:
        return self._lease_message(WorkerMessageKind.LEASE_ACCEPTED, command, {
            "progress": 0.0, "detail_code": "accepted",
        })

    def renew(self, command: LeaseCommand, progress: float, detail_code: str = "running") -> Mapping[str, Any]:
        heartbeat = LeaseHeartbeat(command.lease_id, command.fencing_token, progress, detail_code)
        return self._lease_message(WorkerMessageKind.LEASE_RENEW, command, {
            "progress": heartbeat.progress, "detail_code": heartbeat.detail_code,
        })

    def complete(
        self, command: LeaseCommand, result_refs: tuple[str, ...],
        metadata: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        completion = LeaseCompletion(
            command.lease_id, command.fencing_token, result_refs, metadata or {},
        )
        return self._lease_message(WorkerMessageKind.LEASE_COMPLETED, command, {
            "result_refs": list(completion.result_refs), "metadata": dict(completion.metadata),
        })

    def fail(
        self, command: LeaseCommand, error_code: str, *, retryable: bool = True,
    ) -> Mapping[str, Any]:
        failure = LeaseFailure(command.lease_id, command.fencing_token, error_code, retryable)
        return self._lease_message(WorkerMessageKind.LEASE_FAILED, command, {
            "error_code": failure.error_code, "retryable": failure.retryable,
        })

    def drain(self) -> Mapping[str, Any]:
        _, payload = self._send(
            "/internal/workers/messages", WorkerMessageKind.WORKER_DRAIN, {},
        )
        return payload

    def _lease_message(
        self, kind: WorkerMessageKind, command: LeaseCommand,
        extra: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        payload = {
            "lease_id": command.lease_id, "tenant_id": command.tenant_id,
            "fencing_token": command.fencing_token, **dict(extra),
        }
        _, acknowledgement = self._send("/internal/workers/messages", kind, payload)
        return acknowledgement
