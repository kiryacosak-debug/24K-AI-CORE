"""Tenant-scoped generation job lifecycle, leases, retries and idempotency."""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, replace
from enum import Enum
from threading import RLock
from typing import Any, Mapping, Protocol
from uuid import uuid4

from core24k.auth.session import PrincipalContext, require_same_tenant


class JobError(RuntimeError):
    """Base error for invalid or unavailable generation jobs."""


class JobNotFound(JobError):
    """Job is not visible to the authenticated tenant."""


class JobConflict(JobError):
    """Requested transition conflicts with the current job state."""


class IdempotencyConflict(JobConflict):
    """An idempotency key was reused for a different request."""


class LeaseLost(JobConflict):
    """Worker no longer owns a valid lease for this job."""


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobOperation(str, Enum):
    GENERATE = "generate"
    EDIT = "edit"
    VIDEO = "video"


def retry_delay_seconds(attempt_count: int, *, base_seconds: float = 2.0, max_seconds: float = 300.0) -> float:
    """Deterministic capped exponential backoff; attempt_count starts at one."""
    if attempt_count < 1 or not math.isfinite(base_seconds) or not math.isfinite(max_seconds):
        raise ValueError("attempt_count must be positive and backoff bounds finite")
    if base_seconds <= 0 or max_seconds < base_seconds or max_seconds > 86400:
        raise ValueError("backoff bounds must satisfy 0 < base <= max <= 86400")
    return min(base_seconds * (2 ** min(attempt_count - 1, 16)), max_seconds)


@dataclass(frozen=True)
class JobRequest:
    operation: JobOperation
    payload: Mapping[str, Any]
    idempotency_key: str
    profile_id: str | None = None
    max_attempts: int = 3

    def __post_init__(self) -> None:
        if not self.idempotency_key.strip() or len(self.idempotency_key) > 128:
            raise ValueError("idempotency_key must contain 1..128 characters")
        if not 1 <= self.max_attempts <= 10:
            raise ValueError("max_attempts must be between 1 and 10")
        encoded = json.dumps(dict(self.payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        if len(encoded.encode("utf-8")) > 64 * 1024:
            raise ValueError("job payload exceeds 64 KiB")
        if not isinstance(self.payload.get("prompt", ""), str):
            raise ValueError("prompt must be text")
        if len(self.payload.get("prompt", "")) > 12000:
            raise ValueError("prompt exceeds 12,000 characters")
        if not isinstance(self.payload.get("model_id", "default"), str):
            raise ValueError("model_id must be text")
        _request_hash(self.operation, self.profile_id, self.payload)


@dataclass(frozen=True)
class GenerationJob:
    job_id: str
    tenant_id: str
    owner_subject: str
    profile_id: str | None
    operation: JobOperation
    payload: Mapping[str, Any]
    request_hash: str
    idempotency_key: str
    status: JobStatus
    attempt_count: int
    max_attempts: int
    created_at: float
    updated_at: float
    available_at: float
    lease_owner: str | None = None
    lease_token: str | None = None
    lease_expires_at: float | None = None
    cancel_requested: bool = False
    error_code: str | None = None
    result_ref: str | None = None
    finished_at: float | None = None


@dataclass(frozen=True)
class JobEvent:
    event_id: str
    job_id: str
    tenant_id: str
    sequence: int
    actor_subject: str
    event_type: str
    from_status: str | None
    to_status: str
    reason_code: str | None
    created_at: float


def _request_hash(
    operation: JobOperation, profile_id: str | None, payload: Mapping[str, Any]
) -> str:
    canonical = json.dumps(
        {"operation": operation.value, "profile_id": profile_id, "payload": dict(payload)},
        sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _validate_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    value = json.loads(json.dumps(dict(payload), ensure_ascii=False, allow_nan=False))
    if not isinstance(value, dict):
        raise ValueError("job payload must be a JSON object")
    forbidden = re.compile(r"(?:token|password|secret|api[_-]?key|authorization|signed[_-]?url|embedding|image[_-]?bytes)", re.I)

    def inspect(node: Any) -> None:
        if isinstance(node, dict):
            for key, child in node.items():
                if not isinstance(key, str) or forbidden.search(key):
                    raise ValueError("job payload contains a credential, raw image, or biometric field")
                inspect(child)
        elif isinstance(node, list):
            for child in node:
                inspect(child)

    inspect(value)
    return value


class GenerationJobRepository(Protocol):
    def create(self, job: GenerationJob, context: PrincipalContext) -> GenerationJob: ...
    def get(self, job_id: str, context: PrincipalContext) -> GenerationJob: ...
    def list_for(self, context: PrincipalContext, limit: int = 50) -> tuple[GenerationJob, ...]: ...
    def claim_next(
        self, context: PrincipalContext, worker_id: str, now: float, lease_seconds: int,
        job_id: str | None = None,
    ) -> GenerationJob | None: ...
    def heartbeat(
        self, job_id: str, lease_token: str, context: PrincipalContext,
        now: float, lease_seconds: int,
    ) -> GenerationJob: ...
    def report_progress(
        self, job_id: str, lease_token: str, context: PrincipalContext,
        now: float, progress: int,
    ) -> None: ...
    def complete(
        self, job_id: str, lease_token: str, context: PrincipalContext,
        now: float, result_ref: str,
    ) -> GenerationJob: ...
    def fail(
        self, job_id: str, lease_token: str, context: PrincipalContext,
        now: float, error_code: str, retry_delay: float, retryable: bool = True,
    ) -> GenerationJob: ...
    def cancel(self, job_id: str, context: PrincipalContext, now: float) -> GenerationJob: ...
    def acknowledge_cancel(
        self, job_id: str, lease_token: str, context: PrincipalContext, now: float
    ) -> GenerationJob: ...
    def events_for(self, job_id: str, context: PrincipalContext) -> tuple[JobEvent, ...]: ...


class InMemoryGenerationJobRepository:
    """Thread-safe test adapter; not durable and not suitable for production workers."""

    def __init__(self) -> None:
        self._jobs: dict[str, GenerationJob] = {}
        self._idempotency: dict[tuple[str, str, str], str] = {}
        self._events: dict[str, list[JobEvent]] = {}
        self._lock = RLock()

    @staticmethod
    def _tenant(job: GenerationJob, context: PrincipalContext) -> None:
        try:
            require_same_tenant(job.tenant_id, context)
        except PermissionError as exc:
            raise JobNotFound("job is private or unavailable") from exc
        if job.owner_subject != context.principal.user_id:
            raise JobNotFound("job is private or unavailable")

    def _event(
        self, job: GenerationJob, actor: str, event_type: str,
        old: JobStatus | None, new: JobStatus, now: float, reason: str | None = None,
    ) -> None:
        events = self._events.setdefault(job.job_id, [])
        events.append(JobEvent(
            event_id=str(uuid4()), job_id=job.job_id, tenant_id=job.tenant_id,
            sequence=len(events) + 1, actor_subject=actor, event_type=event_type,
            from_status=old.value if old else None, to_status=new.value,
            reason_code=reason, created_at=now,
        ))

    def create(self, job: GenerationJob, context: PrincipalContext) -> GenerationJob:
        require_same_tenant(job.tenant_id, context)
        if job.owner_subject != context.principal.user_id:
            raise JobNotFound("job owner must match authenticated account")
        key = (job.tenant_id, job.owner_subject, job.idempotency_key)
        with self._lock:
            existing_id = self._idempotency.get(key)
            if existing_id:
                existing = self._jobs[existing_id]
                if existing.request_hash != job.request_hash:
                    raise IdempotencyConflict("idempotency key belongs to a different request")
                return existing
            if job.job_id in self._jobs:
                raise JobConflict("job id already exists")
            self._jobs[job.job_id] = job
            self._idempotency[key] = job.job_id
            self._event(job, job.owner_subject, "job.queued", None, job.status, job.created_at)
            return job

    def get(self, job_id: str, context: PrincipalContext) -> GenerationJob:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise JobNotFound("job is private or unavailable")
            self._tenant(job, context)
            return job

    def list_for(self, context: PrincipalContext, limit: int = 50) -> tuple[GenerationJob, ...]:
        if not 1 <= limit <= 200:
            raise ValueError("limit must be between 1 and 200")
        with self._lock:
            jobs = [
                job for job in self._jobs.values()
                if job.tenant_id == context.tenant.tenant_id
                and job.owner_subject == context.principal.user_id
            ]
            return tuple(sorted(jobs, key=lambda item: (item.created_at, item.job_id), reverse=True)[:limit])

    def claim_next(
        self, context: PrincipalContext, worker_id: str, now: float, lease_seconds: int,
        job_id: str | None = None,
    ) -> GenerationJob | None:
        if not worker_id.strip() or not 1 <= lease_seconds <= 3600:
            raise ValueError("worker_id and a lease between 1 and 3600 seconds are required")
        with self._lock:
            for job in tuple(self._jobs.values()):
                if job.tenant_id != context.tenant.tenant_id or (job_id is not None and job.job_id != job_id):
                    continue
                if job.status is JobStatus.RUNNING and job.lease_expires_at is not None and job.lease_expires_at <= now:
                    status = (JobStatus.CANCELLED if job.cancel_requested else
                              JobStatus.QUEUED if job.attempt_count < job.max_attempts else JobStatus.FAILED)
                    updated = replace(
                        job, status=status, lease_owner=None, lease_token=None, lease_expires_at=None,
                        error_code="lease_expired", available_at=now, updated_at=now,
                        finished_at=now if status in (JobStatus.FAILED, JobStatus.CANCELLED) else None,
                    )
                    self._jobs[job.job_id] = updated
                    self._event(updated, worker_id, "job.lease_expired", JobStatus.RUNNING, status, now, "lease_expired")
            candidates = [
                job for job in self._jobs.values()
                if job.tenant_id == context.tenant.tenant_id
                and (job_id is None or job.job_id == job_id)
                and job.status is JobStatus.QUEUED and not job.cancel_requested
                and job.available_at <= now
            ]
            if not candidates:
                return None
            job = min(candidates, key=lambda item: (item.available_at, item.created_at, item.job_id))
            token = str(uuid4())
            claimed = replace(
                job, status=JobStatus.RUNNING, attempt_count=job.attempt_count + 1,
                lease_owner=worker_id, lease_token=token,
                lease_expires_at=now + lease_seconds, updated_at=now,
            )
            self._jobs[job.job_id] = claimed
            self._event(claimed, worker_id, "job.claimed", JobStatus.QUEUED, JobStatus.RUNNING, now)
            return claimed

    def _leased(
        self, job_id: str, lease_token: str, context: PrincipalContext, now: float
    ) -> GenerationJob:
        job = self.get(job_id, context)
        if (
            job.status is not JobStatus.RUNNING or job.lease_token != lease_token
            or job.lease_expires_at is None or job.lease_expires_at <= now
        ):
            raise LeaseLost("worker lease is missing, expired, or belongs to another worker")
        return job

    def heartbeat(
        self, job_id: str, lease_token: str, context: PrincipalContext,
        now: float, lease_seconds: int,
    ) -> GenerationJob:
        if not 1 <= lease_seconds <= 3600:
            raise ValueError("lease_seconds must be between 1 and 3600")
        with self._lock:
            job = self._leased(job_id, lease_token, context, now)
            if job.cancel_requested:
                raise JobConflict("cancellation has been requested")
            updated = replace(job, lease_expires_at=now + lease_seconds, updated_at=now)
            self._jobs[job_id] = updated
            return updated

    def report_progress(
        self, job_id: str, lease_token: str, context: PrincipalContext,
        now: float, progress: int,
    ) -> None:
        if type(progress) is not int or not 0 <= progress <= 100:
            raise ValueError("progress must be an integer from 0 to 100")
        with self._lock:
            job = self._leased(job_id, lease_token, context, now)
            if job.cancel_requested:
                raise JobConflict("cancellation has been requested")
            events = self._events.get(job_id, [])
            previous = 0
            for event in reversed(events):
                if event.event_type == "job.claimed":
                    break
                if event.event_type == "job.progress" and event.reason_code and event.reason_code.startswith("progress:"):
                    previous = int(event.reason_code[9:])
                    break
            if progress <= previous:
                return
            self._event(job, job.lease_owner or job.owner_subject, "job.progress",
                        JobStatus.RUNNING, JobStatus.RUNNING, now, f"progress:{progress}")

    def complete(
        self, job_id: str, lease_token: str, context: PrincipalContext,
        now: float, result_ref: str,
    ) -> GenerationJob:
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", result_ref):
            raise ValueError("result_ref must be an opaque private asset identifier, not a URL")
        with self._lock:
            job = self._leased(job_id, lease_token, context, now)
            if job.cancel_requested:
                raise JobConflict("cancellation has been requested; acknowledge cancellation instead")
            updated = replace(
                job, status=JobStatus.SUCCEEDED, result_ref=result_ref, updated_at=now,
                finished_at=now, lease_owner=None, lease_token=None, lease_expires_at=None,
            )
            self._jobs[job_id] = updated
            self._event(updated, job.lease_owner or job.owner_subject, "job.succeeded", JobStatus.RUNNING, JobStatus.SUCCEEDED, now)
            return updated

    def fail(
        self, job_id: str, lease_token: str, context: PrincipalContext,
        now: float, error_code: str, retry_delay: float, retryable: bool = True,
    ) -> GenerationJob:
        if not error_code or len(error_code) > 96 or retry_delay < 0 or retry_delay > 86400 or not math.isfinite(retry_delay):
            raise ValueError("a bounded error code and retry delay between 0 and 86400 seconds are required")
        with self._lock:
            job = self._leased(job_id, lease_token, context, now)
            status = JobStatus.QUEUED if retryable and job.attempt_count < job.max_attempts else JobStatus.FAILED
            updated = replace(
                job, status=status, error_code=error_code, updated_at=now,
                available_at=now + retry_delay if status is JobStatus.QUEUED else now,
                finished_at=now if status is JobStatus.FAILED else None,
                lease_owner=None, lease_token=None, lease_expires_at=None,
            )
            self._jobs[job_id] = updated
            self._event(updated, job.lease_owner or job.owner_subject, "job.retry_scheduled" if status is JobStatus.QUEUED else "job.failed", JobStatus.RUNNING, status, now, error_code)
            return updated

    def cancel(self, job_id: str, context: PrincipalContext, now: float) -> GenerationJob:
        with self._lock:
            job = self.get(job_id, context)
            if job.status in (JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED):
                return job
            if job.status is JobStatus.QUEUED:
                updated = replace(job, status=JobStatus.CANCELLED, updated_at=now, finished_at=now)
                self._event(updated, context.principal.user_id, "job.cancelled", JobStatus.QUEUED, JobStatus.CANCELLED, now)
            else:
                updated = replace(job, cancel_requested=True, updated_at=now)
                self._event(updated, context.principal.user_id, "job.cancel_requested", JobStatus.RUNNING, JobStatus.RUNNING, now)
            self._jobs[job_id] = updated
            return updated

    def acknowledge_cancel(
        self, job_id: str, lease_token: str, context: PrincipalContext, now: float
    ) -> GenerationJob:
        with self._lock:
            job = self._leased(job_id, lease_token, context, now)
            if not job.cancel_requested:
                raise JobConflict("cancellation was not requested")
            updated = replace(
                job, status=JobStatus.CANCELLED, updated_at=now, finished_at=now,
                lease_owner=None, lease_token=None, lease_expires_at=None,
            )
            self._jobs[job_id] = updated
            self._event(updated, job.lease_owner or job.owner_subject, "job.cancelled", JobStatus.RUNNING, JobStatus.CANCELLED, now)
            return updated

    def events_for(self, job_id: str, context: PrincipalContext) -> tuple[JobEvent, ...]:
        self.get(job_id, context)
        with self._lock:
            return tuple(self._events.get(job_id, ()))


class GenerationJobService:
    """Validates ownership and creates private, idempotent jobs."""

    def __init__(self, repository: GenerationJobRepository, profiles: Any | None = None) -> None:
        self.repository = repository
        self.profiles = profiles

    def submit(self, request: JobRequest, context: PrincipalContext, *, now: float) -> GenerationJob:
        if request.profile_id is not None:
            if self.profiles is None:
                raise JobConflict("profile repository is required when profile_id is supplied")
            # get() enforces tenant visibility; generation may use a readable public template.
            self.profiles.get(request.profile_id, context)
        payload = _validate_payload(request.payload)
        digest = _request_hash(request.operation, request.profile_id, payload)
        job = GenerationJob(
            job_id=str(uuid4()), tenant_id=context.tenant.tenant_id,
            owner_subject=context.principal.user_id, profile_id=request.profile_id,
            operation=request.operation, payload=payload, request_hash=digest,
            idempotency_key=request.idempotency_key, status=JobStatus.QUEUED,
            attempt_count=0, max_attempts=request.max_attempts,
            created_at=now, updated_at=now, available_at=now,
        )
        return self.repository.create(job, context)
