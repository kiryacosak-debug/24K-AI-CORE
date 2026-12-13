"""Generation job queue and worker lease contracts."""
from core24k.jobs.worker import BackendFailure, GenerationWorker, WorkerExecutionContext, WorkerOutcome
from core24k.jobs.native_backend import NativeImageBackend, NativeVideoBackend, TrainedModelProof
from core24k.jobs.engine import (
    GenerationJob, GenerationJobService, InMemoryGenerationJobRepository,
    IdempotencyConflict, JobConflict, JobEvent, JobNotFound, JobOperation,
    JobRequest, JobStatus, LeaseLost, retry_delay_seconds,
)

__all__ = [
    "BackendFailure", "GenerationWorker", "WorkerExecutionContext", "WorkerOutcome",
    "NativeImageBackend", "NativeVideoBackend", "TrainedModelProof",
    "GenerationJob", "GenerationJobService", "InMemoryGenerationJobRepository",
    "IdempotencyConflict", "JobConflict", "JobEvent", "JobNotFound",
    "JobOperation", "JobRequest", "JobStatus", "LeaseLost", "retry_delay_seconds",
]
