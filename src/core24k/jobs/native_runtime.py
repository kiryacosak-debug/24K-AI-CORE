"""Composition root for the native 24K image/video job worker.

Model construction and checkpoint loading stay explicit: this module only
connects already verified native backends to the durable job lifecycle.
"""
from __future__ import annotations

from core24k.jobs.engine import GenerationJobRepository, JobOperation
from core24k.jobs.native_backend import NativeImageBackend, NativeVideoBackend
from core24k.jobs.worker import GenerationWorker


def create_native_worker(
    repository: GenerationJobRepository,
    *,
    image_backend: NativeImageBackend,
    video_backend: NativeVideoBackend,
    lease_seconds: int = 120,
) -> GenerationWorker:
    """Bind Generate + Edit to the native image engine and Video to native video."""
    return GenerationWorker(
        repository,
        {
            JobOperation.GENERATE: image_backend,
            JobOperation.EDIT: image_backend,
            JobOperation.VIDEO: video_backend,
        },
        lease_seconds=lease_seconds,
    )
