"""Tenant-aware broker consumer; broker messages are wake-up signals, not job payloads."""
from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Callable, Protocol
from core24k.auth.session import PrincipalContext
from core24k.jobs.worker import GenerationWorker, WorkerOutcome

class MessageDeduplicator(Protocol):
    def seen_or_record(self, message_id: str, *, now: float) -> bool:
        """Atomically return True if already recorded, otherwise record and return False."""
        ...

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
    """Validates wake-up messages and runs a tenant-scoped worker poll."""
    def __init__(
        self,
        worker: GenerationWorker,
        deduplicator: MessageDeduplicator,
        context_for_tenant: Callable[[str], PrincipalContext],
    ) -> None:
        self.worker = worker
        self.deduplicator = deduplicator
        self.context_for_tenant = context_for_tenant

    def handle(self, *, message_id: str, tenant_id: str, event_type: str, aggregate_id: str, worker_id: str, now: float) -> DispatchResult:
        if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,200}", message_id):
            raise ValueError("invalid message id")
        if not tenant_id or len(tenant_id) > 256 or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", aggregate_id):
            raise ValueError("invalid tenant or aggregate id")
        if event_type != "generation_job.queued":
            return DispatchResult(message_id, "ignored")
        if self.deduplicator.seen_or_record(message_id, now=now):
            return DispatchResult(message_id, "duplicate")
        context = self.context_for_tenant(tenant_id)
        if context.tenant.tenant_id != tenant_id:
            raise PermissionError("tenant context mismatch")
        outcome = self.worker.run_once(context, worker_id, now=now)
        return DispatchResult(message_id, "dispatched" if outcome else "no_work", outcome)
