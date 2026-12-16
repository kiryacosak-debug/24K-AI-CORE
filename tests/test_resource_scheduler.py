import pytest
from core24k.scheduling.resources import ResourceRequest, ResourceScheduler, WorkerCapacity


def req(key, tenant="t1", memory=400, priority=0, caps=frozenset(), at=0):
    return ResourceRequest(key, tenant, "image", memory, caps, priority, at)


def test_scheduler_respects_memory_capabilities_and_tenant_quota():
    s = ResourceScheduler(lease_seconds=10, max_active_per_tenant=1)
    s.register_worker(WorkerCapacity("gpu-a", "cuda", 1200, 2, frozenset({"image", "bf16"})))
    s.submit(req("a", memory=700, caps=frozenset({"image", "bf16"}), priority=5))
    s.submit(req("b", memory=400, caps=frozenset({"image"}), priority=1))
    s.submit(req("c", tenant="t2", memory=400, caps=frozenset({"image"})))
    leases = s.schedule(now=1)
    assert [item.request_id for item in leases] == ["a", "c"]
    assert s.snapshot(now=1)["queued"] == 1


def test_expired_lease_requeues_before_later_tenant_work():
    s = ResourceScheduler(lease_seconds=2, max_active_per_tenant=1)
    s.register_worker(WorkerCapacity("cpu-a", "cpu", 512, 1, frozenset({"pose"})))
    s.submit(req("a", memory=512, caps=frozenset({"pose"})))
    first = s.schedule(now=1)[0]
    s.submit(req("b", memory=512, caps=frozenset({"pose"}), at=2))
    assert s.schedule(now=2) == ()
    retry = s.schedule(now=3)[0]
    assert retry.request_id == "a"
    assert retry.attempt == 1
    s.complete(retry.lease_id, tenant_id="t1", worker_id="cpu-a")
    second = s.schedule(now=4)[0]
    assert second.request_id == "b"
    assert first.lease_id != retry.lease_id


def test_unhealthy_worker_is_not_assigned():
    s = ResourceScheduler()
    s.register_worker(WorkerCapacity("gpu-a", "cuda", 1000, 1, frozenset({"video"}), healthy=False))
    s.submit(req("v", memory=100, caps=frozenset({"video"})))
    assert s.schedule(now=0) == ()
    assert s.snapshot(now=0)["queued"] == 1


def test_release_is_tenant_scoped():
    s = ResourceScheduler()
    s.register_worker(WorkerCapacity("cpu", "cpu", 1000, 1, frozenset()))
    s.submit(req("a", memory=1))
    lease = s.schedule(now=0)[0]
    with pytest.raises(LookupError):
        s.release(lease.lease_id, tenant_id="other")
    s.release(lease.lease_id, tenant_id="t1")


def test_expired_lease_requeues_request_with_incremented_attempt():
    s = ResourceScheduler(lease_seconds=2)
    s.register_worker(WorkerCapacity("gpu", "cuda", 1000, 1, frozenset({"image"})))
    s.submit(req("recover", memory=500, caps=frozenset({"image"})))
    first = s.schedule(now=1)[0]
    assert s.snapshot(now=3)["queued"] == 1
    second = s.schedule(now=3)[0]
    assert second.request_id == first.request_id
    assert second.attempt == 1
    assert second.lease_id != first.lease_id


def test_expired_lease_is_dead_lettered_after_attempt_limit():
    s = ResourceScheduler(lease_seconds=1)
    s.register_worker(WorkerCapacity("cpu", "cpu", 1000, 1, frozenset({"image"})))
    s.submit(ResourceRequest("poison", "t1", "image", 100, max_attempts=1))
    s.schedule(now=0)
    assert s.snapshot(now=1)["failed"] == 1
    assert s.failed_requests()[0].request_id == "poison"


def test_lease_renewal_and_completion_are_worker_and_tenant_scoped():
    s = ResourceScheduler(lease_seconds=5)
    s.register_worker(WorkerCapacity("gpu", "cuda", 1000, 1, frozenset({"image"})))
    s.submit(req("long", memory=500, caps=frozenset({"image"})))
    lease = s.schedule(now=10)[0]
    with pytest.raises(LookupError):
        s.renew(lease.lease_id, tenant_id="t1", worker_id="other", now=12)
    renewed = s.renew(lease.lease_id, tenant_id="t1", worker_id="gpu", now=12)
    assert renewed.expires_at == 17
    s.complete(lease.lease_id, tenant_id="t1", worker_id="gpu")
    assert s.snapshot(now=13)["active_leases"] == 0


def test_retryable_failure_requeues_and_non_retryable_failure_is_terminal():
    s = ResourceScheduler(lease_seconds=10)
    s.register_worker(WorkerCapacity("cpu", "cpu", 1000, 1, frozenset({"image"})))
    s.submit(req("retry", memory=10))
    lease = s.schedule(now=0)[0]
    s.fail(lease.lease_id, tenant_id="t1", worker_id="cpu", retryable=True)
    assert s.snapshot(now=1)["queued"] == 1
    retry = s.schedule(now=1)[0]
    assert retry.attempt == 1
    s.fail(retry.lease_id, tenant_id="t1", worker_id="cpu", retryable=False)
    assert s.failed_requests()[0].request_id == "retry"
