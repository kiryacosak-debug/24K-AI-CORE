from core24k.auth.session import PrincipalContext, TenantScope
from core24k.profiles.access import ProfilePrincipal
from core24k.dispatcher.consumer import (
    HMACDispatchMessageVerifier, InMemoryMessageDeduplicator, WorkerDispatcher,
)
from core24k.jobs.engine import GenerationJobService, InMemoryGenerationJobRepository, JobOperation, JobRequest
from core24k.jobs.worker import GenerationWorker

class Backend:
    def execute(self, job, context):
        return "private-asset-123"

def context(tenant):
    return PrincipalContext(ProfilePrincipal(tenant), TenantScope(tenant), "issuer", "audience", 2_000_000_000)

def signed(verifier, *, message_id="evt-1", tenant_id="tenant-a", event_type="generation_job.queued", aggregate_id="job-1"):
    return verifier.sign(
        message_id=message_id, tenant_id=tenant_id,
        event_type=event_type, aggregate_id=aggregate_id,
    )

def test_dispatcher_wakes_tenant_worker_and_deduplicates():
    ctx=context("tenant-a")
    repo=InMemoryGenerationJobRepository()
    service=GenerationJobService(repo)
    service.submit(JobRequest(JobOperation.GENERATE, {"prompt":"portrait"}, "key-1"), ctx, now=1)
    worker=GenerationWorker(repo, {JobOperation.GENERATE: Backend()})
    verifier=HMACDispatchMessageVerifier(b"x" * 32)
    dispatcher=WorkerDispatcher(worker, InMemoryMessageDeduplicator(), lambda tenant: context(tenant), verifier)
    signature=signed(verifier)
    first=dispatcher.handle(message_id="evt-1",tenant_id="tenant-a",event_type="generation_job.queued",aggregate_id="job-1",signature=signature,worker_id="worker-a",now=2)
    again=dispatcher.handle(message_id="evt-1",tenant_id="tenant-a",event_type="generation_job.queued",aggregate_id="job-1",signature=signature,worker_id="worker-a",now=3)
    assert first.status == "dispatched"
    assert first.outcome.status.value == "succeeded"
    assert again.status == "duplicate"

def test_dispatcher_rejects_context_tenant_mismatch():
    verifier=HMACDispatchMessageVerifier(b"x" * 32)
    dispatcher=WorkerDispatcher(
        GenerationWorker(InMemoryGenerationJobRepository(), {}),
        InMemoryMessageDeduplicator(), lambda tenant: context("other"), verifier,
    )
    try:
        dispatcher.handle(
            message_id="evt-2",tenant_id="tenant-a",event_type="generation_job.queued",
            aggregate_id="job-1",signature=verifier.sign(
                message_id="evt-2",tenant_id="tenant-a",
                event_type="generation_job.queued",aggregate_id="job-1",
            ),worker_id="worker-a",now=2,
        )
    except PermissionError:
        pass
    else:
        raise AssertionError("tenant mismatch must fail closed")

def test_dispatcher_rejects_tampered_tenant_before_context_creation():
    verifier=HMACDispatchMessageVerifier(b"x" * 32)
    called=[]
    dispatcher=WorkerDispatcher(
        GenerationWorker(InMemoryGenerationJobRepository(), {}),
        InMemoryMessageDeduplicator(),
        lambda tenant: called.append(tenant) or context(tenant),
        verifier,
    )
    original=signed(verifier)
    try:
        dispatcher.handle(
            message_id="evt-1",tenant_id="tenant-b",event_type="generation_job.queued",
            aggregate_id="job-1",signature=original,worker_id="worker-a",now=2,
        )
    except PermissionError:
        pass
    else:
        raise AssertionError("tampered tenant must be rejected")
    assert called == []

def test_dispatcher_rejects_missing_or_malformed_signature():
    verifier=HMACDispatchMessageVerifier(b"x" * 32)
    dispatcher=WorkerDispatcher(
        GenerationWorker(InMemoryGenerationJobRepository(), {}),
        InMemoryMessageDeduplicator(), lambda tenant: context(tenant), verifier,
    )
    try:
        dispatcher.handle(
            message_id="evt-1",tenant_id="tenant-a",event_type="generation_job.queued",
            aggregate_id="job-1",signature="bad",worker_id="worker-a",now=2,
        )
    except PermissionError:
        pass
    else:
        raise AssertionError("invalid signature must fail closed")

def test_dispatch_signing_secret_must_be_strong():
    try:
        HMACDispatchMessageVerifier(b"short")
    except ValueError:
        pass
    else:
        raise AssertionError("weak secret must be rejected")
