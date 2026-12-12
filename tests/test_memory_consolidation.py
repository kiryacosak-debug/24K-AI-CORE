from datetime import datetime, timedelta, timezone

import pytest
import torch

from core24k.memory.consolidation import (
    ConsolidationAction, MemoryCandidate, MemoryConsolidator,
)
from core24k.memory.neural import TenantNeuralMemoryStore


NOW = datetime(2026, 12, 12, tzinfo=timezone.utc)


def candidate(
    entry_id="m1", tenant_id="tenant-a", key=None, *,
    salience=0.9, confidence=0.9, support_count=4,
    occurred_at=None, rights_verified=True, protected=False,
):
    key = torch.tensor([1.0, 0.0, 0.0]) if key is None else key
    return MemoryCandidate(
        entry_id=entry_id, tenant_id=tenant_id, key=key,
        value=torch.tensor([0.0, 1.0, 0.0]), source="verified-observation",
        license_id="license:test", rights_verified=rights_verified,
        salience=salience, confidence=confidence, support_count=support_count,
        occurred_at=occurred_at or NOW, protected=protected,
    )


def test_unique_high_value_memory_is_retained_and_inserted():
    store = TenantNeuralMemoryStore(3)
    result = MemoryConsolidator().consolidate(candidate(), store, now=NOW)
    assert result.action is ConsolidationAction.RETAINED
    assert len(store) == 1
    assert store.entries_for_tenant("tenant-a")[0].entry_id == "m1"


def test_near_duplicate_reinforces_without_overwriting_vectors():
    store = TenantNeuralMemoryStore(3)
    consolidator = MemoryConsolidator()
    consolidator.consolidate(candidate(), store, now=NOW)
    original_value = store.entries_for_tenant("tenant-a")[0].value.clone()
    result = consolidator.consolidate(
        candidate("m2", key=torch.tensor([0.9999, 0.01, 0.0]), support_count=2),
        store, now=NOW,
    )
    assert result.action is ConsolidationAction.REINFORCED
    assert result.matched_entry_id == "m1"
    assert consolidator.reinforcement_count("tenant-a", "m1") == 2
    assert len(store) == 1
    assert torch.equal(store.entries_for_tenant("tenant-a")[0].value, original_value)


def test_tenant_isolation_prevents_cross_tenant_deduplication():
    store = TenantNeuralMemoryStore(3)
    policy = MemoryConsolidator()
    policy.consolidate(candidate(), store, now=NOW)
    result = policy.consolidate(candidate("other", "tenant-b"), store, now=NOW)
    assert result.action is ConsolidationAction.RETAINED
    assert len(store) == 2


def test_low_value_old_memory_is_deferred_but_protected_memory_is_retained():
    store = TenantNeuralMemoryStore(3)
    policy = MemoryConsolidator()
    old = candidate(
        "old", key=torch.tensor([0.0, 1.0, 0.0]), salience=0.0,
        confidence=0.0, support_count=1, occurred_at=NOW - timedelta(days=365),
    )
    result = policy.consolidate(old, store, now=NOW)
    assert result.action is ConsolidationAction.DEFERRED
    protected = candidate(
        "protected", key=torch.tensor([0.0, 0.0, 1.0]), salience=0.0,
        confidence=0.0, support_count=1, protected=True,
    )
    assert policy.consolidate(protected, store, now=NOW).action is ConsolidationAction.RETAINED


def test_unverified_rights_fail_closed():
    store = TenantNeuralMemoryStore(3)
    with pytest.raises(PermissionError):
        MemoryConsolidator().consolidate(candidate(rights_verified=False), store, now=NOW)


def test_future_timestamp_is_clamped_to_current_time_for_recency():
    store = TenantNeuralMemoryStore(3)
    policy = MemoryConsolidator()
    future = candidate(
        "future", occurred_at=NOW + timedelta(days=100),
        salience=0.0, confidence=0.0, support_count=1,
    )
    current = candidate(
        "current", key=torch.tensor([0.0, 0.0, 1.0]),
        occurred_at=NOW, salience=0.0, confidence=0.0, support_count=1,
    )
    future_result = policy.consolidate(future, store, now=NOW)
    current_result = policy.consolidate(current, store, now=NOW)
    assert future_result.score == pytest.approx(current_result.score)
