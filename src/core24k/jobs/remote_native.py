"""Bridge authenticated distributed leases to CORE's native inference backends.

The resolver is deployment-owned and must resolve a task's tenant/profile scope
from trusted server-side records. Worker-supplied tenant strings are never used
to construct an authenticated principal.
"""
from __future__ import annotations

import hashlib
import json
import time
from typing import Callable, Mapping, cast

from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.jobs.engine import GenerationJob, JobOperation, JobStatus
from core24k.jobs.worker import BackendFailure, GenerationBackend, WorkerExecutionContext
from core24k.scheduling.remote_worker import (
    RemoteExecutionFailure,
    RemoteWorkerExecutionContext,
)
from core24k.scheduling.worker_protocol import LeaseCommand


PrincipalContextResolver = Callable[[LeaseCommand], PrincipalContext]
CancellationResolver = Callable[[LeaseCommand], bool]


class _NativeExecutionContext:
    """Adapt the distributed lease context to native backend callbacks."""

    def __init__(
        self,
        remote: RemoteWorkerExecutionContext,
        principal_context: PrincipalContext,
        command: LeaseCommand,
        cancellation_resolver: CancellationResolver | None,
    ) -> None:
        self._remote = remote
        self.principal_context = principal_context
        self._command = command
        self._cancellation_resolver = cancellation_resolver

    def heartbeat(self, _now: float) -> None:
        self._remote.heartbeat(0.5, "inference_running")

    def cancellation_requested(self) -> bool:
        if self._cancellation_resolver is None:
            return False
        return bool(self._cancellation_resolver(self._command))


class RemoteNativeTaskExecutor:
    """Execute remote leases through the same native Generate/Edit/Video backends."""

    def __init__(
        self,
        backends: Mapping[JobOperation, GenerationBackend],
        principal_context_resolver: PrincipalContextResolver,
        *,
        cancellation_resolver: CancellationResolver | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.backends = dict(backends)
        self.principal_context_resolver = principal_context_resolver
        self.cancellation_resolver = cancellation_resolver
        self.clock = clock

    def execute(
        self,
        command: LeaseCommand,
        context: RemoteWorkerExecutionContext,
    ) -> tuple[tuple[str, ...], Mapping[str, object]]:
        try:
            operation = JobOperation(command.operation)
        except ValueError as exc:
            raise RemoteExecutionFailure("unsupported_operation", retryable=False) from exc
        backend = self.backends.get(operation)
        if backend is None:
            raise RemoteExecutionFailure("native_backend_unavailable", retryable=False)

        try:
            principal = self.principal_context_resolver(command)
            if not isinstance(principal, PrincipalContext):
                raise PermissionError("task principal could not be authenticated")
            require_same_tenant(command.tenant_id, principal)
            now = int(self.clock())
            if principal.expires_at <= now:
                raise PermissionError("delegated principal context expired")

            payload = dict(command.parameters)
            profile_id = payload.pop("profile_id", None)
            if not isinstance(profile_id, str) or not profile_id.strip():
                raise ValueError("profile_id is required for native output storage")
            if operation is JobOperation.EDIT:
                if len(command.input_refs) != 1:
                    raise ValueError("Edit requires exactly one authorized source asset")
                supplied_source = payload.get("source_asset_id")
                if supplied_source is not None and supplied_source != command.input_refs[0]:
                    raise ValueError("Edit source asset does not match the leased input")
                payload["source_asset_id"] = command.input_refs[0]
            elif command.input_refs:
                payload.setdefault("reference_asset_ids", list(command.input_refs))

            max_attempts = payload.pop("max_attempts", 3)
            if type(max_attempts) is not int or not 1 <= max_attempts <= 10:
                raise ValueError("invalid task retry limit")
            canonical = json.dumps(
                {"operation": operation.value, "profile_id": profile_id, "payload": payload},
                sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
            )
            job = GenerationJob(
                job_id=command.request_id,
                tenant_id=principal.tenant.tenant_id,
                owner_subject=principal.principal.user_id,
                profile_id=profile_id,
                operation=operation,
                payload=payload,
                request_hash=hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
                idempotency_key=command.request_id,
                status=JobStatus.RUNNING,
                attempt_count=1,
                max_attempts=max_attempts,
                created_at=float(now),
                updated_at=float(now),
                available_at=float(now),
            )
            native_context = _NativeExecutionContext(
                context, principal, command, self.cancellation_resolver,
            )
            result_ref = backend.execute(job, cast(WorkerExecutionContext, native_context))
            if not isinstance(result_ref, str) or not result_ref.strip():
                raise RuntimeError("native backend returned no private result reference")
            return (result_ref,), {
                "operation": operation.value,
                "model_id": str(payload.get("model_id", "default")),
                "profile_id": profile_id,
            }
        except RemoteExecutionFailure:
            raise
        except BackendFailure as exc:
            raise RemoteExecutionFailure(exc.code, retryable=exc.retryable) from exc
        except PermissionError as exc:
            raise RemoteExecutionFailure("task_scope_denied", retryable=False) from exc
        except (KeyError, TypeError, ValueError) as exc:
            raise RemoteExecutionFailure("invalid_native_task_contract", retryable=False) from exc
        except Exception as exc:
            raise RemoteExecutionFailure("native_task_execution_failed", retryable=True) from exc
