from core24k.auth.session import PrincipalContext, TenantScope
from core24k.profiles.access import ProfilePrincipal
from core24k.dispatcher.consumer import InMemoryMessageDeduplicator, WorkerDispatcher
from core24k.jobs.engine import GenerationJobService, InMemoryGenerationJobRepository, JobOperation, JobRequest
from core24k.jobs.worker import GenerationWorker

class Backend:
    def execute(self, job, context):
        return "private-asset-123"

def context(tenant):
    return PrincipalContext(ProfilePrincipal(tenant), TenantScope(tenant), "issuer", "audience", 2_000_000_000)

def test_dispatcher_wakes_tenant_worker_and_deduplicates():
    ctx=context("tenant-a")
    repo=InMemoryGenerationJobRepository()
    service=GenerationJobService(repo)
    service.submit(JobRequest(JobOperation.GENERATE, {"prompt":"portrait"}, "key-1"), ctx, now=1)
    worker=GenerationWorker(repo, {JobOperation.GENERATE: Backend()})
    dispatcher=WorkerDispatcher(worker, InMemoryMessageDeduplicator(), lambda tenant: context(tenant))
    first=dispatcher.handle(message_id="evt-1",tenant_id="tenant-a",event_type="generation_job.queued",aggregate_id="job-1",worker_id="worker-a",now=2)
    again=dispatcher.handle(message_id="evt-1",tenant_id="tenant-a",event_type="generation_job.queued",aggregate_id="job-1",worker_id="worker-a",now=3)
    assert first.status == "dispatched"
    assert first.outcome.status.value == "succeeded"
    assert again.status == "duplicate"

def test_dispatcher_rejects_context_tenant_mismatch():
    dispatcher=WorkerDispatcher(GenerationWorker(InMemoryGenerationJobRepository(),{}),InMemoryMessageDeduplicator(),lambda tenant: context("other"))
    try:
        dispatcher.handle(message_id="evt-2",tenant_id="tenant-a",event_type="generation_job.queued",aggregate_id="job-1",worker_id="worker-a",now=2)
    except PermissionError:
        pass
    else:
        raise AssertionError("tenant mismatch must fail closed")
