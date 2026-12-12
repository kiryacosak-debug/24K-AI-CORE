from contextlib import contextmanager

import pytest
import torch

from core24k.auth.session import PrincipalContext, TenantScope
from core24k.profiles.access import ProfilePrincipal
from core24k.memory.neural import NeuralMemoryEntry
from core24k.memory.postgres import PostgresNeuralMemoryRepository


def context(subject="tenant-a"):
    return PrincipalContext(
        principal=ProfilePrincipal(user_id=subject, is_admin=False),
        tenant=TenantScope(tenant_id=subject),
        issuer="issuer", audience="audience", expires_at=2_000_000_000,
    )


class Cursor:
    def __init__(self, rows=()):
        self.rows = list(rows)
        self.calls = []
    def __enter__(self): return self
    def __exit__(self, *args): return False
    def execute(self, query, params=()): self.calls.append((query, params))
    def fetchall(self): return self.rows
    def fetchone(self): return self.rows.pop(0) if self.rows else None


class Connection:
    def __init__(self, cursor): self._cursor = cursor
    def __enter__(self): return self
    def __exit__(self, *args): return False
    @contextmanager
    def transaction(self): yield
    def cursor(self): return self._cursor


def factory(cursor):
    @contextmanager
    def connect():
        yield Connection(cursor)
    return connect


def entry(tenant="tenant-a"):
    return NeuralMemoryEntry(
        entry_id="memory-1", tenant_id=tenant,
        key=torch.tensor([1.0, 0.0]), value=torch.tensor([0.0, 1.0]),
        source="verified-experience", license_id="license:test", rights_verified=True,
    )


def test_vector_codec_round_trip_is_float32_and_exact():
    vector = torch.tensor([1.25, -2.5, 0.0], dtype=torch.float64)
    encoded = PostgresNeuralMemoryRepository._encode(vector, 3)
    decoded = PostgresNeuralMemoryRepository._decode(encoded, 3)
    assert decoded.dtype is torch.float32
    assert torch.equal(decoded, vector.float())


def test_add_sets_authenticated_tenant_and_uses_binary_vectors():
    cursor = Cursor()
    repository = PostgresNeuralMemoryRepository(factory(cursor), width=2)
    repository.add(entry(), context())
    assert cursor.calls[0][1] == ("tenant-a",)
    query, params = cursor.calls[1]
    assert "INSERT INTO core_neural_memories" in query
    assert params[0:3] == ("tenant-a", "memory-1", 2)
    assert isinstance(params[3], bytes) and isinstance(params[4], bytes)


def test_cross_tenant_add_is_rejected_before_database_access():
    cursor = Cursor()
    repository = PostgresNeuralMemoryRepository(factory(cursor), width=2)
    with pytest.raises(PermissionError):
        repository.add(entry("tenant-b"), context("tenant-a"))
    assert cursor.calls == []


def test_retrieval_is_tenant_filtered_and_ranked_deterministically():
    rows = [
        ("a", "tenant-a", 2, PostgresNeuralMemoryRepository._encode(torch.tensor([0.0, 1.0]), 2),
         PostgresNeuralMemoryRepository._encode(torch.tensor([1.0, 0.0]), 2),
         "source", "license:test", True),
        ("b", "tenant-a", 2, PostgresNeuralMemoryRepository._encode(torch.tensor([1.0, 0.0]), 2),
         PostgresNeuralMemoryRepository._encode(torch.tensor([0.0, 1.0]), 2),
         "source", "license:test", True),
    ]
    cursor = Cursor(rows)
    repository = PostgresNeuralMemoryRepository(factory(cursor), width=2)
    batch = repository.retrieve(torch.tensor([1.0, 0.0]), tenant_id="tenant-a", context=context())
    assert batch.entry_ids == ("b", "a")
    assert cursor.calls[-1][1] == ("tenant-a",)


def test_wrong_tenant_retrieval_fails_before_database_access():
    cursor = Cursor()
    repository = PostgresNeuralMemoryRepository(factory(cursor), width=2)
    with pytest.raises(PermissionError):
        repository.retrieve(torch.tensor([1.0, 0.0]), tenant_id="tenant-b", context=context())
    assert cursor.calls == []


def test_reinforcement_uses_authenticated_tenant_and_returns_durable_counter():
    cursor = Cursor([(3,)])
    repository = PostgresNeuralMemoryRepository(factory(cursor), width=2)
    assert repository.reinforce("memory-1", amount=2, context=context()) == 3
    assert cursor.calls[-1][1] == (2, "tenant-a", "memory-1")


def test_missing_reinforcement_target_fails_closed():
    cursor = Cursor()
    repository = PostgresNeuralMemoryRepository(factory(cursor), width=2)
    with pytest.raises(KeyError):
        repository.reinforce("missing", amount=1, context=context())



def test_reinforcement_operation_is_idempotent_after_retry():
    first = Cursor([("op-1",), (5,)])
    repository = PostgresNeuralMemoryRepository(factory(first), width=2)
    assert repository.reinforce(
        "memory-1", amount=2, context=context(), operation_id="plan-42"
    ) == 5
    assert "core_neural_memory_reinforcement_events" in first.calls[1][0]

    retry = Cursor([None, ("memory-1", 2), (5,)])
    repository = PostgresNeuralMemoryRepository(factory(retry), width=2)
    assert repository.reinforce(
        "memory-1", amount=2, context=context(), operation_id="plan-42"
    ) == 5
    assert not any(
        "INSERT INTO core_neural_memory_reinforcements" in query
        for query, _ in retry.calls
    )


def test_reinforcement_operation_id_cannot_be_reused_for_another_payload():
    cursor = Cursor([None, ("other-memory", 2)])
    repository = PostgresNeuralMemoryRepository(factory(cursor), width=2)
    with pytest.raises(ValueError, match="different reinforcement"):
        repository.reinforce(
            "memory-1", amount=2, context=context(), operation_id="plan-42"
        )


def test_reinforcement_operation_id_is_validated():
    repository = PostgresNeuralMemoryRepository(factory(Cursor()), width=2)
    with pytest.raises(ValueError, match="operation_id"):
        repository.reinforce(
            "memory-1", amount=1, context=context(), operation_id=" "
        )
