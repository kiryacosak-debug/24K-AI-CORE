"""Backend-neutral worker runner for claimed generation jobs."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Mapping, Protocol

from core24k.auth.session import PrincipalContext
from core24k.jobs.engine import (
    GenerationJob, GenerationJobRepository, JobOperation, JobStatus,
    LeaseLost, retry_delay_seconds,
)


class BackendFailure(RuntimeError):
    """Sanitized backend failure; never place raw provider messages in job history."""

    def __init__(self, code: str, *, retryable: bool = True) -> None:
        if not re.fullmatch(r"[a-z0-9_.-]{1,96}", code):
            raise ValueError("backend error code must be a short lowercase identifier")
        self.code = code
        self.retryable = retryable
        super().__init__(code)


class GenerationBackend(Protocol):
    def execute(self, job: GenerationJob, context: "WorkerExecutionContext") -> str:
        """Run inference and return an opaque private asset identifier."""
        ...


@dataclass(frozen=True)
class WorkerOutcome:
    job_id: str
    status: JobStatus
    error_code: str | None = None


class WorkerExecutionContext:
    """Lease-aware callbacks exposed to a long-running backend adapter."""

    def __init__(
        self, repository: GenerationJobRepository, job: GenerationJob,
        context: PrincipalContext, lease_seconds: int,
    ) -> None:
        self._repository = repository
        self._job = job
        self._principal_context = context
        self._lease_seconds = lease_seconds
        self.last_seen_at = job.updated_at
        self.last_progress = 0

    @property
    def principal_context(self) -> PrincipalContext:
        """Authenticated owner context for tenant-scoped backend asset operations."""
        return self._principal_context

    def heartbeat(self, now: float) -> GenerationJob:
        if isinstance(now, bool) or not isinstance(now, (int, float)) or not math.isfinite(now):
            raise ValueError("heartbeat time must be finite")
        if self._job.lease_token is None:
            raise LeaseLost("job has no active lease token")
        updated = self._repository.heartbeat(
            self._job.job_id, self._job.lease_token, self._principal_context,
            now, self._lease_seconds,
        )
        self.last_seen_at = max(self.last_seen_at, now)
        return updated

    def report_progress(self, step: int, total: int, now: float) -> None:
        if isinstance(now, bool) or not isinstance(now, (int, float)) or not math.isfinite(now):
            raise ValueError("progress time must be finite")
        if type(step) is not int or type(total) is not int or total < 1 or not 0 <= step <= total:
            raise ValueError("progress step must be within a positive total")
        progress = min(99, (step * 100) // total)
        self.heartbeat(now)
        if progress > self.last_progress:
            self._repository.report_progress(
                self._job.job_id, self._job.lease_token or "", self._principal_context,
                now, progress,
            )
            self.last_progress = progress

    def cancellation_requested(self) -> bool:
        return self._repository.get(self._job.job_id, self._principal_context).cancel_requested


class GenerationWorker:
    """Claims one job, invokes its operation adapter, and commits its outcome."""

    def __init__(
        self, repository: GenerationJobRepository,
        backends: Mapping[JobOperation, GenerationBackend],
        *, lease_seconds: int = 120,
    ) -> None:
        if type(lease_seconds) is not int or not 1 <= lease_seconds <= 3600:
            raise ValueError("lease_seconds must be an integer between 1 and 3600")
        self.repository = repository
        self.backends = dict(backends)
        self.lease_seconds = lease_seconds

    def run_once(
        self, context: PrincipalContext, worker_id: str, *, now: float,
        job_id: str | None = None,
    ) -> WorkerOutcome | None:
        if not isinstance(worker_id, str) or not worker_id.strip() or len(worker_id) > 128:
            raise ValueError("worker_id must contain 1..128 characters")
        if isinstance(now, bool) or not isinstance(now, (int, float)) or not math.isfinite(now):
            raise ValueError("worker time must be finite")
        if job_id is not None and (
            not isinstance(job_id, str) or not job_id.strip() or len(job_id) > 128
        ):
            raise ValueError("job_id must be a non-empty string of at most 128 characters")
        job = self.repository.claim_next(context, worker_id, now, self.lease_seconds, job_id=job_id)
        if job is None:
            return None
        if job.lease_token is None:
            raise LeaseLost("repository returned a claimed job without a lease token")
        execution = WorkerExecutionContext(self.repository, job, context, self.lease_seconds)
        if job.cancel_requested:
            cancelled = self.repository.acknowledge_cancel(
                job.job_id, job.lease_token, context, now
            )
            return WorkerOutcome(job.job_id, cancelled.status)
        backend = self.backends.get(job.operation)
        if backend is None:
            failed = self.repository.fail(
                job.job_id, job.lease_token, context, now,
                "backend_unavailable", 0, retryable=False,
            )
            return WorkerOutcome(job.job_id, failed.status, failed.error_code)
        try:
            result_ref = backend.execute(job, execution)
            if not isinstance(result_ref, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", result_ref):
                raise BackendFailure("invalid_result_reference", retryable=False)
        except BackendFailure as exc:
            event_time = max(now, execution.last_seen_at)
            current = self.repository.get(job.job_id, context)
            if current.cancel_requested:
                cancelled = self.repository.acknowledge_cancel(
                    job.job_id, job.lease_token, context, event_time
                )
                return WorkerOutcome(job.job_id, cancelled.status)
            failed = self.repository.fail(
                job.job_id, job.lease_token, context, event_time, exc.code,
                retry_delay_seconds(job.attempt_count) if exc.retryable else 0,
                retryable=exc.retryable,
            )
            return WorkerOutcome(job.job_id, failed.status, failed.error_code)
        except Exception:
            event_time = max(now, execution.last_seen_at)
            current = self.repository.get(job.job_id, context)
            if current.cancel_requested:
                cancelled = self.repository.acknowledge_cancel(
                    job.job_id, job.lease_token, context, event_time
                )
                return WorkerOutcome(job.job_id, cancelled.status)
            failed = self.repository.fail(
                job.job_id, job.lease_token, context, event_time, "backend_error",
                retry_delay_seconds(job.attempt_count), retryable=True,
            )
            return WorkerOutcome(job.job_id, failed.status, failed.error_code)
        event_time = max(now, execution.last_seen_at)
        current = self.repository.get(job.job_id, context)
        if current.cancel_requested:
            cancelled = self.repository.acknowledge_cancel(
                job.job_id, job.lease_token, context, event_time
            )
            return WorkerOutcome(job.job_id, cancelled.status)
        completed = self.repository.complete(
            job.job_id, job.lease_token, context, event_time, result_ref
        )
        return WorkerOutcome(job.job_id, completed.status)
