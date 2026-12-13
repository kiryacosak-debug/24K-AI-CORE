from dataclasses import replace

import pytest

from core24k.auth.session import PrincipalContext, TenantScope
from core24k.jobs.worker import BackendFailure, GenerationWorker
from core24k.jobs.postgres import PostgresGenerationJobRepository
from core24k.jobs.sqlite import SQLiteGenerationJobRepository
from core24k.jobs.engine import (
    GenerationJobService, IdempotencyConflict, InMemoryGenerationJobRepository,
    JobConflict, JobOperation, JobRequest, JobStatus, LeaseLost, retry_delay_seconds,
)
from core24k.profiles.access import ProfilePrincipal


def context(subject="account-1"):
    return PrincipalContext(
        principal=ProfilePrincipal(subject), tenant=TenantScope(subject),
        issuer="issuer", audience="audience", expires_at=2_000_000_000,
    )


def request(key="request-1", prompt="a portrait", max_attempts=3):
    return JobRequest(
        operation=JobOperation.GENERATE,
        payload={"prompt": prompt, "model_id": "test-model", "output_size": "1024"},
        idempotency_key=key, max_attempts=max_attempts,
    )


def service():
    repo = InMemoryGenerationJobRepository()
    return GenerationJobService(repo), repo


def test_submit_is_idempotent_and_does_not_duplicate_jobs():
    svc, repo = service()
    first = svc.submit(request(), context(), now=100)
    same = svc.submit(request(), context(), now=101)
    assert first.job_id == same.job_id
    assert len(repo.list_for(context())) == 1
    assert repo.events_for(first.job_id, context())[0].event_type == "job.queued"


def test_reusing_idempotency_key_for_different_request_is_rejected():
    svc, _ = service()
    svc.submit(request(), context(), now=100)
    with pytest.raises(IdempotencyConflict):
        svc.submit(request(prompt="different"), context(), now=101)


def test_claim_heartbeat_and_complete_requires_current_lease():
    svc, repo = service()
    job = svc.submit(request(), context(), now=100)
    claimed = repo.claim_next(context(), "worker-a", 101, 30)
    assert claimed and claimed.status is JobStatus.RUNNING
    assert claimed.attempt_count == 1
    extended = repo.heartbeat(job.job_id, claimed.lease_token, context(), 110, 30)
    assert extended.lease_expires_at == 140
    done = repo.complete(job.job_id, claimed.lease_token, context(), 120, "asset-result-1")
    assert done.status is JobStatus.SUCCEEDED
    assert done.result_ref == "asset-result-1"
    assert done.lease_token is None
    with pytest.raises(LeaseLost):
        repo.complete(job.job_id, claimed.lease_token, context(), 121, "asset-stale")


def test_failure_retries_then_becomes_terminal():
    svc, repo = service()
    job = svc.submit(request(max_attempts=2), context(), now=10)
    first = repo.claim_next(context(), "worker", 10, 10)
    queued = repo.fail(job.job_id, first.lease_token, context(), 11, "upstream_busy", 5)
    assert queued.status is JobStatus.QUEUED
    assert queued.available_at == 16
    assert repo.claim_next(context(), "worker", 15, 10) is None
    second = repo.claim_next(context(), "worker", 16, 10)
    failed = repo.fail(job.job_id, second.lease_token, context(), 17, "upstream_busy", 5)
    assert failed.status is JobStatus.FAILED
    assert failed.finished_at == 17


def test_expired_lease_is_requeued_or_terminal_and_old_worker_cannot_finish():
    svc, repo = service()
    job = svc.submit(request(max_attempts=2), context(), now=1)
    first = repo.claim_next(context(), "worker-a", 2, 5)
    second = repo.claim_next(context(), "worker-b", 8, 5)
    assert second and second.job_id == job.job_id and second.attempt_count == 2
    with pytest.raises(LeaseLost):
        repo.complete(job.job_id, first.lease_token, context(), 9, "asset-stale")
    assert repo.complete(job.job_id, second.lease_token, context(), 9, "asset-fresh").status is JobStatus.SUCCEEDED


def test_cancel_queued_and_running_jobs():
    svc, repo = service()
    queued = svc.submit(request(), context(), now=1)
    assert repo.cancel(queued.job_id, context(), 2).status is JobStatus.CANCELLED
    running = svc.submit(request(key="second"), context(), now=3)
    claimed = repo.claim_next(context(), "worker", 3, 30)
    assert claimed.job_id == running.job_id
    requested = repo.cancel(running.job_id, context(), 4)
    assert requested.cancel_requested
    with pytest.raises(JobConflict):
        repo.heartbeat(running.job_id, claimed.lease_token, context(), 5, 30)
    assert repo.acknowledge_cancel(running.job_id, claimed.lease_token, context(), 5).status is JobStatus.CANCELLED


def test_jobs_and_history_are_private_to_their_owner():
    svc, repo = service()
    job = svc.submit(request(), context("account-1"), now=1)
    assert repo.list_for(context("account-2")) == ()
    with pytest.raises(Exception):
        repo.get(job.job_id, context("account-2"))
    assert [event.sequence for event in repo.events_for(job.job_id, context())] == [1]


def test_request_payload_is_bounded_and_json_only():
    with pytest.raises(ValueError):
        JobRequest(JobOperation.GENERATE, {"prompt": "x" * 13000}, "key")
    with pytest.raises((TypeError, ValueError)):
        JobRequest(JobOperation.GENERATE, {"blob": b"not-json"}, "key")


def test_job_migration_adds_rls_claim_index_and_append_only_history():
    from pathlib import Path
    sql = Path("migrations/postgres/0003_generation_job_queue.sql").read_text()
    postgres = Path("src/core24k/jobs/postgres.py").read_text()
    assert "ORDER BY available_at, created_at LIMIT 1 FOR UPDATE SKIP LOCKED" in postgres
    assert "FOR UPDATE SKIP LOCKED" in postgres
    assert "ENABLE ROW LEVEL SECURITY" in sql
    assert "FORCE ROW LEVEL SECURITY" in sql
    assert "core_generation_jobs_claim_idx" in sql
    assert "BEFORE UPDATE OR DELETE ON core_generation_job_events" in sql
    assert "current_setting('app.tenant_id', true)" in sql



def test_exponential_backoff_is_capped_and_validated():
    assert [retry_delay_seconds(n) for n in (1, 2, 3, 4)] == [2, 4, 8, 16]
    assert retry_delay_seconds(20) == 300
    with pytest.raises(ValueError):
        retry_delay_seconds(0)


def test_result_reference_rejects_external_urls():
    svc, repo = service()
    job = svc.submit(request(), context(), now=1)
    claimed = repo.claim_next(context(), "worker", 1, 30)
    with pytest.raises(ValueError):
        repo.complete(job.job_id, claimed.lease_token, context(), 2, "https://public.example/image.png")



def test_job_payload_rejects_credentials_and_biometric_embeddings():
    svc, _ = service()
    with pytest.raises(ValueError):
        svc.submit(
            JobRequest(JobOperation.GENERATE, {"prompt": "ok", "api_key": "secret"}, "bad-1"),
            context(), now=1,
        )
    with pytest.raises(ValueError):
        svc.submit(
            JobRequest(JobOperation.GENERATE, {"face_embedding": [0.1, 0.2]}, "bad-2"),
            context(), now=1,
        )


def test_postgres_repository_is_importable():
    assert PostgresGenerationJobRepository is not None



class SuccessfulBackend:
    def execute(self, job, context):
        assert not context.cancellation_requested()
        context.heartbeat(2)
        return "asset-generated-1"


class BusyBackend:
    def execute(self, job, context):
        raise BackendFailure("provider_busy", retryable=True)


class PermanentBackend:
    def execute(self, job, context):
        raise BackendFailure("invalid_request", retryable=False)


def test_worker_runs_backend_and_persists_private_result_reference():
    svc, repo = service()
    job = svc.submit(request(), context(), now=1)
    worker = GenerationWorker(repo, {JobOperation.GENERATE: SuccessfulBackend()}, lease_seconds=30)
    outcome = worker.run_once(context(), "worker-a", now=1)
    assert outcome.job_id == job.job_id
    assert outcome.status is JobStatus.SUCCEEDED
    assert repo.get(job.job_id, context()).result_ref == "asset-generated-1"


def test_worker_retries_transient_failures_without_leaking_provider_text():
    svc, repo = service()
    job = svc.submit(request(), context(), now=1)
    worker = GenerationWorker(repo, {JobOperation.GENERATE: BusyBackend()})
    outcome = worker.run_once(context(), "worker-a", now=1)
    assert outcome.status is JobStatus.QUEUED
    assert outcome.error_code == "provider_busy"
    assert repo.get(job.job_id, context()).available_at == 3


def test_worker_does_not_retry_permanent_backend_failures():
    svc, repo = service()
    job = svc.submit(request(), context(), now=1)
    worker = GenerationWorker(repo, {JobOperation.GENERATE: PermanentBackend()})
    outcome = worker.run_once(context(), "worker-a", now=1)
    assert outcome.status is JobStatus.FAILED
    assert outcome.error_code == "invalid_request"



def test_sqlite_repository_persists_jobs_and_events_across_instances(tmp_path):
    path = tmp_path / "core-jobs.sqlite3"
    repository = SQLiteGenerationJobRepository(path)
    service = GenerationJobService(repository)
    created = service.submit(request(), context(), now=100)

    reopened = SQLiteGenerationJobRepository(path)
    persisted = reopened.get(created.job_id, context())
    assert persisted.job_id == created.job_id
    assert persisted.status is JobStatus.QUEUED
    assert [event.event_type for event in reopened.events_for(created.job_id, context())] == ["job.queued"]


def test_sqlite_repository_claim_heartbeat_complete_and_tenant_isolation(tmp_path):
    repository = SQLiteGenerationJobRepository(tmp_path / "jobs.sqlite3")
    service = GenerationJobService(repository)
    job = service.submit(request(), context(), now=10)
    claimed = repository.claim_next(context(), "sqlite-worker", 11, 30)
    assert claimed is not None
    assert claimed.job_id == job.job_id
    extended = repository.heartbeat(job.job_id, claimed.lease_token, context(), 15, 30)
    assert extended.lease_expires_at == 45
    completed = repository.complete(job.job_id, claimed.lease_token, context(), 20, "sqlite-asset")
    assert completed.status is JobStatus.SUCCEEDED
    with pytest.raises(Exception):
        repository.get(job.job_id, context("different-account"))
    assert [event.to_status for event in repository.events_for(job.job_id, context())] == [
        "queued", "running", "succeeded"
    ]


def test_sqlite_repository_rejects_ephemeral_memory_database():
    with pytest.raises(ValueError):
        SQLiteGenerationJobRepository(":memory:")



def test_expired_running_job_with_cancel_request_becomes_cancelled():
    svc, repo = service()
    job = svc.submit(request(), context(), now=1)
    claimed = repo.claim_next(context(), "worker", 2, 5)
    repo.cancel(job.job_id, context(), 3)
    assert repo.claim_next(context(), "reaper", 8, 5) is None
    final = repo.get(job.job_id, context())
    assert final.status is JobStatus.CANCELLED
    assert final.finished_at == 8


def test_sqlite_expired_running_job_with_cancel_request_becomes_cancelled(tmp_path):
    repo = SQLiteGenerationJobRepository(tmp_path / "cancel-expiry.sqlite3")
    svc = GenerationJobService(repo)
    job = svc.submit(request(), context(), now=1)
    claimed = repo.claim_next(context(), "worker", 2, 5)
    assert claimed is not None
    repo.cancel(job.job_id, context(), 3)
    assert repo.claim_next(context(), "reaper", 8, 5) is None
    final = repo.get(job.job_id, context())
    assert final.status is JobStatus.CANCELLED
    assert final.finished_at == 8
