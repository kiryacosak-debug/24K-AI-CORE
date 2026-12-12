import pytest
from core24k.auth.session import PrincipalContext, TenantScope
from core24k.profiles.access import ProfilePrincipal
from core24k.outbox.relay import InMemoryOutboxRepository, OutboxEvent, OutboxRelay, retry_delay_seconds
from core24k.dispatch.signing import HMACDispatchMessageSigner

def ctx(subject="tenant-a"):
    return PrincipalContext(ProfilePrincipal(subject), TenantScope(subject), "issuer", "audience", 2_000_000_000)

class Publisher:
    def __init__(self, fail=False):
        self.messages = []
        self.fail = fail
    def publish(self, message):
        if self.fail:
            raise RuntimeError("private provider details must not leak")
        self.messages.append(message)

def event(tenant="tenant-a", payload=None):
    return OutboxEvent("event-1", tenant, "generation_job", "job-1",
        "generation_job.queued", payload or {"job_id":"job-1","operation":"generate"}, 1, 1)

def test_relay_publishes_and_marks_event():
    repo = InMemoryOutboxRepository()
    repo.add(event())
    publisher = Publisher()
    signer = HMACDispatchMessageSigner(b"x" * 32)
    relay = OutboxRelay(repo, publisher, signer)
    assert relay.run_once(ctx(), "relay-1", now=2) == "published"
    assert len(publisher.messages) == 1
    assert publisher.messages[0].message_id == "event-1"
    assert signer.verify(
        message_id=publisher.messages[0].message_id,
        tenant_id=publisher.messages[0].tenant_id,
        event_type=publisher.messages[0].event_type,
        aggregate_id=publisher.messages[0].aggregate_id,
        signature=publisher.messages[0].signature,
    )
    assert relay.run_once(ctx(), "relay-1", now=3) is None

def test_publish_failure_schedules_retry_without_leaking_error():
    repo = InMemoryOutboxRepository()
    repo.add(event())
    relay = OutboxRelay(repo, Publisher(fail=True), HMACDispatchMessageSigner(b"x" * 32))
    assert relay.run_once(ctx(), "relay-1", now=2) == "retry_scheduled"
    claimed = repo.claim_next(ctx(), "relay-2", now=2.5, lease_seconds=20)
    assert claimed is None
    claimed = repo.claim_next(ctx(), "relay-2", now=3, lease_seconds=20)
    assert claimed is not None
    assert claimed.last_error_code == "publisher_error"

def test_relay_rejects_sensitive_payloads():
    repo = InMemoryOutboxRepository()
    with pytest.raises(ValueError):
        repo.add(event(payload={"job_id":"job-1","prompt":"private prompt"}))

def test_tenant_isolation_and_backoff():
    repo = InMemoryOutboxRepository()
    repo.add(event())
    assert repo.claim_next(ctx("tenant-b"), "relay-b", 2, 10) is None
    assert [retry_delay_seconds(n) for n in (1,2,3,4)] == [1,2,4,8]

def test_relay_requires_valid_lease():
    repo = InMemoryOutboxRepository()
    repo.add(event())
    claimed = repo.claim_next(ctx(), "relay", 2, 10)
    with pytest.raises(RuntimeError):
        repo.mark_published(claimed.outbox_id, "wrong", ctx(), 3)
