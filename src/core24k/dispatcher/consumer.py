"""Authenticated tenant-aware broker consumer.

Broker messages are signed wake-up signals, never trusted job payloads. The
signature binds the message ID, tenant, event type and aggregate ID.
"""
from __future__ import annotations
import hashlib
import hmac
import json
import re
from dataclasses import dataclass
from typing import Callable, Protocol
from core24k.auth.session import PrincipalContext
from core24k.jobs.worker import GenerationWorker, WorkerOutcome


class MessageDeduplicator(Protocol):
    def seen_or_record(self, message_id: str, *, now: float) -> bool:
        """Atomically return True if already recorded, otherwise record and return False."""
        ...


class DispatchMessageVerifier(Protocol):
    def verify(
        self, *, message_id: str, tenant_id: str, event_type: str,
        aggregate_id: str, signature: str,
    ) -> bool:
        """Verify an authenticated broker envelope."""
        ...


class HMACDispatchMessageVerifier:
    """HMAC-SHA256 envelope signer/verifier using a deployment-held secret."""

    def __init__(self, secret: bytes) -> None:
        if not isinstance(secret, bytes) or len(secret) < 32:
            raise ValueError("dispatch signing secret must contain at least 32 bytes")
        self._secret = secret

    @staticmethod
    def _payload(*, message_id: str, tenant_id: str, event_type: str, aggregate_id: str) -> bytes:
        return json.dumps(
            [message_id, tenant_id, event_type, aggregate_id],
            ensure_ascii=False, separators=(",", ":"),
        ).encode("utf-8")

    def sign(self, *, message_id: str, tenant_id: str, event_type: str, aggregate_id: str) -> str:
        return hmac.new(
            self._secret,
            self._payload(
                message_id=message_id, tenant_id=tenant_id,
                event_type=event_type, aggregate_id=aggregate_id,
            ),
            hashlib.sha256,
        ).hexdigest()

    def verify(
        self, *, message_id: str, tenant_id: str, event_type: str,
        aggregate_id: str, signature: str,
    ) -> bool:
        if not isinstance(signature, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", signature):
            return False
        expected = self.sign(
            message_id=message_id, tenant_id=tenant_id,
            event_type=event_type, aggregate_id=aggregate_id,
        )
        return hmac.compare_digest(expected, signature.lower())


@dataclass(frozen=True)
class DispatchResult:
    message_id: str
    status: str
    outcome: WorkerOutcome | None = None


class InMemoryMessageDeduplicator:
    """Test adapter only; production must use a durable atomic unique-key store."""
    def __init__(self) -> None:
        self._seen: set[str] = set()

    def seen_or_record(self, message_id: str, *, now: float) -> bool:
        if not message_id or len(message_id) > 200:
            raise ValueError("invalid message id")
        if message_id in self._seen:
            return True
        self._seen.add(message_id)
        return False


class WorkerDispatcher:
    """Verifies a broker envelope before creating tenant context or claiming work."""

    def __init__(
        self,
        worker: GenerationWorker,
        deduplicator: MessageDeduplicator,
        context_for_tenant: Callable[[str], PrincipalContext],
        message_verifier: DispatchMessageVerifier,
    ) -> None:
        self.worker = worker
        self.deduplicator = deduplicator
        self.context_for_tenant = context_for_tenant
        self.message_verifier = message_verifier

    def handle(
        self, *, message_id: str, tenant_id: str, event_type: str,
        aggregate_id: str, signature: str, worker_id: str, now: float,
    ) -> DispatchResult:
        if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,200}", message_id):
            raise ValueError("invalid message id")
        if (
            not isinstance(tenant_id, str)
            or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", tenant_id)
            or not isinstance(aggregate_id, str)
            or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", aggregate_id)
            or not isinstance(event_type, str)
        ):
            raise ValueError("invalid tenant or aggregate id")
        if not self.message_verifier.verify(
            message_id=message_id, tenant_id=tenant_id, event_type=event_type,
            aggregate_id=aggregate_id, signature=signature,
        ):
            raise PermissionError("unauthenticated dispatch message")
        if event_type != "generation_job.queued":
            return DispatchResult(message_id, "ignored")
        if self.deduplicator.seen_or_record(message_id, now=now):
            return DispatchResult(message_id, "duplicate")
        context = self.context_for_tenant(tenant_id)
        if context.tenant.tenant_id != tenant_id:
            raise PermissionError("tenant context mismatch")
        outcome = self.worker.run_once(context, worker_id, now=now)
        return DispatchResult(message_id, "dispatched" if outcome else "no_work", outcome)
