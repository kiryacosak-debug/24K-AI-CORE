import pytest
from core24k.scheduling.resources import ResourceRequest, ResourceScheduler, WorkerCapacity

def req(key, tenant="t1", memory=400, priority=0, caps=frozenset(), at=0):
    return ResourceRequest(key, tenant, "image", memory, caps, priority, at)

def test_scheduler_respects_memory_capabilities_and_tenant_quota():
    s=ResourceScheduler(lease_seconds=10,max_active_per_tenant=1)
    s.register_worker(WorkerCapacity("gpu-a","cuda",1000,2,frozenset({"image","bf16"})))
    s.submit(req("a",memory=700,caps=frozenset({"image","bf16"}),priority=5))
    s.submit(req("b",memory=400,caps=frozenset({"image"}),priority=1))
    s.submit(req("c",tenant="t2",memory=400,caps=frozenset({"image"})))
    leases=s.schedule(now=1)
    assert [x.request_id for x in leases] == ["a","c"]
    assert s.snapshot(now=1)["queued"] == 1

def test_expired_lease_releases_capacity_and_tenant_slot():
    s=ResourceScheduler(lease_seconds=2,max_active_per_tenant=1)
    s.register_worker(WorkerCapacity("cpu-a","cpu",512,1,frozenset({"pose"})))
    s.submit(req("a",memory=512,caps=frozenset({"pose"})))
    first=s.schedule(now=1)[0]
    s.submit(req("b",memory=512,caps=frozenset({"pose"}),at=2))
    assert s.schedule(now=2) == ()
    second=s.schedule(now=3)[0]
    assert second.request_id == "b"
    assert first.lease_id != second.lease_id

def test_unhealthy_worker_is_not_assigned():
    s=ResourceScheduler()
    s.register_worker(WorkerCapacity("gpu-a","cuda",1000,1,frozenset({"video"}),healthy=False))
    s.submit(req("v",memory=100,caps=frozenset({"video"})))
    assert s.schedule(now=0) == ()
    assert s.snapshot(now=0)["queued"] == 1

def test_release_is_tenant_scoped():
    s=ResourceScheduler()
    s.register_worker(WorkerCapacity("cpu","cpu",1000,1,frozenset()))
    s.submit(req("a",memory=1))
    lease=s.schedule(now=0)[0]
    with pytest.raises(LookupError):
        s.release(lease.lease_id,tenant_id="other")
    s.release(lease.lease_id,tenant_id="t1")
