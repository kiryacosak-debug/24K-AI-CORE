"""Append-only audit events with per-tenant hash chains and resource versions.

Audit metadata is deliberately allow-listed. Never put prompts, image bytes,
signed URLs, credentials, biometric embeddings or raw user content in events.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from threading import RLock
from typing import Mapping, Protocol
from uuid import uuid4

from core24k.auth.session import PrincipalContext, require_same_tenant


class AuditLogError(PermissionError):
    """Raised when an audit event is invalid or outside the caller's tenant."""


_ALLOWED_METADATA = frozenset({
    "version",
    "content_sha256",
    "media_type",
    "byte_size",
    "asset_kind",
    "status",
    "reason_code",
    "model_id",
    "parent_event_id",\n    "asset_id",
})


@dataclass(frozen=True)
class AuditEventDraft:
    tenant_id: str
    actor_subject: str
    action: str
    resource_type: str
    resource_id: str
    metadata: Mapping[str, str | int | bool | None]


@dataclass(frozen=True)
class AuditEvent:
    event_id: str
    tenant_id: str
    actor_subject: str
    action: str
    resource_type: str
    resource_id: str
    resource_version: int
    metadata: Mapping[str, str | int | bool | None]
    created_at: str
    sequence: int
    previous_hash: str
    event_hash: str


@dataclass(frozen=True)
class ResourceVersion:
    tenant_id: str
    resource_type: str
    resource_id: str
    version: int
    event_id: str
    content_sha256: str | None
    created_at: str


class AuditRepository(Protocol):
    def append(self, draft: AuditEventDraft, context: PrincipalContext) -> AuditEvent: ...
    def list_for_resource(
        self, resource_type: str, resource_id: str, context: PrincipalContext
    ) -> tuple[AuditEvent, ...]: ...
    def verify_chain(self, context: PrincipalContext) -> bool: ...


def _validate_draft(draft: AuditEventDraft, context: PrincipalContext) -> None:
    require_same_tenant(draft.tenant_id, context)
    if draft.actor_subject != context.principal.user_id:
        raise AuditLogError("audit actor must match the authenticated subject")
    if not all(value.strip() for value in (
        draft.action, draft.resource_type, draft.resource_id
    )):
        raise ValueError("audit action and resource identifiers must be non-empty")
    unknown = set(draft.metadata) - _ALLOWED_METADATA
    if unknown:
        raise ValueError(f"audit metadata contains non-allow-listed fields: {sorted(unknown)}")
    digest = draft.metadata.get("content_sha256")
    if digest is not None and (
        not isinstance(digest, str) or len(digest) != 64
        or any(ch not in "0123456789abcdef" for ch in digest.lower())
    ):
        raise ValueError("content_sha256 must be a 64-character hexadecimal digest")
    for key, value in draft.metadata.items():
        if value is not None and not isinstance(value, (str, int, bool)):
            raise ValueError(f"audit metadata field {key!r} must be a scalar")
        if isinstance(value, str) and len(value) > 256:
            raise ValueError(f"audit metadata field {key!r} is too long")
    size = draft.metadata.get("byte_size")
    if size is not None and (not isinstance(size, int) or size < 0):
        raise ValueError("byte_size must be a non-negative integer")


def _hash_event(event: AuditEvent) -> str:
    payload = {
        "event_id": event.event_id,
        "tenant_id": event.tenant_id,
        "actor_subject": event.actor_subject,
        "action": event.action,
        "resource_type": event.resource_type,
        "resource_id": event.resource_id,
        "resource_version": event.resource_version,
        "metadata": dict(event.metadata),
        "created_at": event.created_at,
        "sequence": event.sequence,
        "previous_hash": event.previous_hash,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _seal(
    draft: AuditEventDraft,
    *,
    version: int,
    sequence: int,
    previous_hash: str,
) -> AuditEvent:
    event = AuditEvent(
        event_id=str(uuid4()),
        tenant_id=draft.tenant_id,
        actor_subject=draft.actor_subject,
        action=draft.action,
        resource_type=draft.resource_type,
        resource_id=draft.resource_id,
        resource_version=version,
        metadata=dict(draft.metadata),
        created_at=datetime.now(timezone.utc).isoformat(),
        sequence=sequence,
        previous_hash=previous_hash,
        event_hash="",
    )
    return replace(event, event_hash=_hash_event(event))


class InMemoryAuditRepository:
    """Test adapter only; production must use append-only DB permissions."""

    def __init__(self) -> None:
        self._events: dict[str, list[AuditEvent]] = {}
        self._versions: dict[tuple[str, str, str], int] = {}
        self._lock = RLock()

    def append(self, draft: AuditEventDraft, context: PrincipalContext) -> AuditEvent:
        _validate_draft(draft, context)
        with self._lock:
            events = self._events.setdefault(draft.tenant_id, [])
            key = (draft.tenant_id, draft.resource_type, draft.resource_id)
            version = self._versions.get(key, 0) + 1
            previous_hash = events[-1].event_hash if events else "0" * 64
            event = _seal(
                draft, version=version, sequence=len(events) + 1,
                previous_hash=previous_hash,
            )
            events.append(event)
            self._versions[key] = version
            return event

    def list_for_resource(
        self, resource_type: str, resource_id: str, context: PrincipalContext
    ) -> tuple[AuditEvent, ...]:
        with self._lock:
            return tuple(
                event for event in self._events.get(context.tenant.tenant_id, [])
                if event.resource_type == resource_type and event.resource_id == resource_id
            )

    def verify_chain(self, context: PrincipalContext) -> bool:
        with self._lock:
            previous = "0" * 64
            for sequence, event in enumerate(self._events.get(context.tenant.tenant_id, []), 1):
                if event.sequence != sequence or event.previous_hash != previous:
                    return False
                if _hash_event(event) != event.event_hash:
                    return False
                previous = event.event_hash
            return True

    def versions_for_resource(
        self, resource_type: str, resource_id: str, context: PrincipalContext
    ) -> tuple[ResourceVersion, ...]:
        events = self.list_for_resource(resource_type, resource_id, context)
        return tuple(
            ResourceVersion(
                tenant_id=e.tenant_id,
                resource_type=e.resource_type,
                resource_id=e.resource_id,
                version=e.resource_version,
                event_id=e.event_id,
                content_sha256=e.metadata.get("content_sha256"),
                created_at=e.created_at,
            )
            for e in events
        )
