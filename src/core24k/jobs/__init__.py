"""Generation job queue and worker lease contracts."""
from core24k.jobs.checkpoints import LoadedNativeCheckpoint, load_verified_checkpoint, sign_checkpoint_manifest
from core24k.jobs.sqlite import SQLiteGenerationJobRepository
from core24k.jobs.postgres import PostgresGenerationJobRepository
from core24k.jobs.worker import BackendFailure, GenerationWorker, WorkerExecutionContext, WorkerOutcome
from core24k.jobs.remote_native import RemoteNativeTaskExecutor
from core24k.jobs.outbox import (
    GenerationOutboxWorker, GenerationResourceOutboxDispatcher,
    GenerationResourceReconciler,
)
from core24k.jobs.engine import (
    GenerationJob, GenerationJobService, InMemoryGenerationJobRepository,
    IdempotencyConflict, JobConflict, JobEvent, JobNotFound, JobOperation,
    JobRequest, JobStatus, LeaseLost, retry_delay_seconds,
)

__all__ = [
    "LoadedNativeCheckpoint", "load_verified_checkpoint", "sign_checkpoint_manifest",
    "SQLiteGenerationJobRepository", "PostgresGenerationJobRepository", "BackendFailure", "GenerationWorker", "WorkerExecutionContext", "WorkerOutcome",
    "RemoteNativeTaskExecutor", "GenerationOutboxWorker", "GenerationResourceOutboxDispatcher", "GenerationResourceReconciler",
    "GenerationJob", "GenerationJobService", "InMemoryGenerationJobRepository",
    "IdempotencyConflict", "JobConflict", "JobEvent", "JobNotFound",
    "JobOperation", "JobRequest", "JobStatus", "LeaseLost", "retry_delay_seconds",
]
