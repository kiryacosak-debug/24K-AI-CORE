"""Lease-based outbox relay with at-least-once delivery semantics."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, replace
from threading import RLock
from typing import Any, Mapping, Protocol
from uuid import uuid4

from core24k.auth.session import PrincipalContext, require_same_tenant


@dataclass(frozen=True)
class OutboxEvent:
    outbox_id: str
    tenant_id: str
    aggregate_type: str
    aggregate_id: str
    event_type: str
    payload: Mapping[str, Any]
    created_at: float
    available_at: float
    attempt_count: int = 0
    published_at: float | None = None
    lease_owner: str | None = None
    lease_token: str | None = None
    lease_expires_at: float | None = None
    last_error_code: str | None = None


@dataclass(frozen=True)
class PublishedMessage:
    message_id: str
    tenant_id: str
    event_type: str
    aggregate_id: str
    payload: Mapping[str, Any]


class OutboxRepository(Protocol):
    def claim_next(self, context: PrincipalContext, worker_id: str, now: float, lease_seconds: int) -> OutboxEvent | None: ...
    def mark_published(self, event_id: str, lease_token: str, context: PrincipalContext, now: float) -> OutboxEvent: ...
    def retry(self, event_id: str, lease_token: str, context: PrincipalContext, now: float, delay: float, error_code: str) -> OutboxEvent: ...


class MessagePublisher(Protocol):
    def publish(self, message: PublishedMessage) -> None:
        """Publish idempotently using message.message_id as the broker deduplication key."""
        ...


def retry_delay_seconds(attempt_count: int, *, base_seconds: float = 1.0, max_seconds: float = 300.0) -> float:
    if attempt_count < 1 or not math.isfinite(base_seconds) or not math.isfinite(max_seconds):
        raise ValueError("attempt_count and finite retry bounds are required")
    if base_seconds <= 0 or max_seconds < base_seconds or max_seconds > 86400:
        raise ValueError("invalid retry bounds")
    return min(base_seconds * (2 ** min(attempt_count - 1, 16)), max_seconds)


def _safe_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    value = json.loads(json.dumps(dict(payload), allow_nan=False))
    forbidden = re.compile(r"(?:prompt|token|password|secret|api[_-]?key|authorization|signed[_-]?url|embedding|image[_-]?bytes|photo|image)", re.I)
    def inspect(node: Any) -> None:
        if isinstance(node, dict):
            for key, child in node.items():
                if not isinstance(key, str) or forbidden.search(key):
                    raise ValueError("outbox payload contains private or sensitive fields")
                inspect(child)
        elif isinstance(node, list):
            for child in node:
                inspect(child)
    inspect(value)
    return value


class InMemoryOutboxRepository:
    """Deterministic test adapter; not durable or suitable for production."""
    def __init__(self) -> None:
        self._events: dict[str, OutboxEvent] = {}
        self._lock = RLock()

    def add(self, event: OutboxEvent) -> None:
        require_same_tenant(event.tenant_id, _context_for_tenant(event.tenant_id))
        _safe_payload(event.payload)
        with self._lock:
            self._events[event.outbox_id] = event

    def claim_next(self, context: PrincipalContext, worker_id: str, now: float, lease_seconds: int) -> OutboxEvent | None:
        if not worker_id.strip() or not 1 <= lease_seconds <= 3600:
            raise ValueError("worker_id and lease duration are required")
        with self._lock:
            candidates = [e for e in self._events.values()
                if e.tenant_id == context.tenant.tenant_id and e.published_at is None
                and e.available_at <= now
                and (e.lease_expires_at is None or e.lease_expires_at <= now)]
            if not candidates:
                return None
            event = min(candidates, key=lambda e: (e.available_at, e.created_at, e.outbox_id))
            claimed = replace(event, attempt_count=event.attempt_count + 1,
                lease_owner=worker_id, lease_token=str(uuid4()), lease_expires_at=now + lease_seconds)
            self._events[event.outbox_id] = claimed
            return claimed

    def _leased(self, event_id: str, token: str, context: PrincipalContext, now: float) -> OutboxEvent:
        event = self._events.get(event_id)
        if event is None or event.tenant_id != context.tenant.tenant_id:
            raise LookupError("outbox event unavailable")
        require_same_tenant(event.tenant_id, context)
        if event.lease_token != token or event.lease_expires_at is None or event.lease_expires_at <= now or event.published_at is not None:
            raise RuntimeError("outbox lease lost")
        return event

    def mark_published(self, event_id: str, lease_token: str, context: PrincipalContext, now: float) -> OutboxEvent:
        with self._lock:
            event = self._leased(event_id, lease_token, context, now)
            updated = replace(event, published_at=now, lease_owner=None, lease_token=None, lease_expires_at=None)
            self._events[event_id] = updated
            return updated

    def retry(self, event_id: str, lease_token: str, context: PrincipalContext, now: float, delay: float, error_code: str) -> OutboxEvent:
        if not math.isfinite(delay) or not 0 <= delay <= 86400 or not re.fullmatch(r"[a-z0-9_.-]{1,96}", error_code):
            raise ValueError("bounded retry delay and sanitized error code required")
        with self._lock:
            event = self._leased(event_id, lease_token, context, now)
            updated = replace(event, available_at=now + delay, lease_owner=None,
                lease_token=None, lease_expires_at=None, last_error_code=error_code)
            self._events[event_id] = updated
            return updated


def _context_for_tenant(tenant_id: str) -> PrincipalContext:
    # Internal test fixture only; production contexts must come from verified identities.
    from core24k.auth.session import TenantScope
    from core24k.profiles.access import ProfilePrincipal
    return PrincipalContext(ProfilePrincipal(tenant_id), TenantScope(tenant_id), "test", "test", 2**31)


class OutboxRelay:
    def __init__(self, repository: OutboxRepository, publisher: MessagePublisher, *, lease_seconds: int = 30) -> None:
        if not 1 <= lease_seconds <= 3600:
            raise ValueError("lease_seconds must be between 1 and 3600")
        self.repository = repository
        self.publisher = publisher
        self.lease_seconds = lease_seconds

    def run_once(self, context: PrincipalContext, worker_id: str, *, now: float) -> str | None:
        event = self.repository.claim_next(context, worker_id, now, self.lease_seconds)
        if event is None:
            return None
        message = PublishedMessage(event.outbox_id, event.tenant_id, event.event_type,
            event.aggregate_id, _safe_payload(event.payload))
        try:
            self.publisher.publish(message)
        except Exception:
            self.repository.retry(event.outbox_id, event.lease_token or "", context, now,
                retry_delay_seconds(event.attempt_count), "publisher_error")
            return "retry_scheduled"
        self.repository.mark_published(event.outbox_id, event.lease_token or "", context, now)
        return "published"
