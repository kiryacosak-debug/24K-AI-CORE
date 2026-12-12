from contextlib import contextmanager

import pytest

from core24k.registry.postgres import PostgresActiveVersionStore


class FakeCursor:
    def __init__(self, responses=()):
        self.responses = list(responses)
        self.statements = []
        self.current = None

    def execute(self, sql, params=()):
        normalized = " ".join(sql.split())
        self.statements.append((normalized, params))
        if "RETURNING" in normalized or normalized.startswith("SELECT active_version"):
            self.current = self.responses.pop(0) if self.responses else None
        else:
            self.current = None

    def fetchone(self):
        return self.current


class FakeConnection:
    def __init__(self, cursor):
        self._cursor = cursor

    @contextmanager
    def transaction(self):
        yield

    @contextmanager
    def cursor(self):
        yield self._cursor


def make_store(responses=()):
    cursor = FakeCursor(responses)
    connection = FakeConnection(cursor)

    @contextmanager
    def factory():
        yield connection

    return PostgresActiveVersionStore(factory, tenant_id="tenant-a"), cursor


def test_initial_registration_is_tenant_bound_and_conflict_fails():
    store, cursor = make_store([("v1",)])
    store.register_initial("flow-dit", "v1")
    assert cursor.statements[0][1] == ("tenant-a",)
    assert cursor.statements[1][1] == ("tenant-a", "flow-dit", "v1")
    assert "ON CONFLICT" in cursor.statements[1][0]

    duplicate, _ = make_store([None])
    with pytest.raises(ValueError, match="already registered"):
        duplicate.register_initial("flow-dit", "v1")


def test_get_active_reads_only_bound_tenant():
    store, cursor = make_store([("v3",)])
    assert store.get_active("flow-dit") == "v3"
    assert cursor.statements[1][1] == ("tenant-a", "flow-dit")


def test_compare_and_swap_is_atomic_and_returns_false_on_stale_head():
    store, cursor = make_store([("v4",)])
    assert store.compare_and_swap(
        "flow-dit", expected_version="v3", new_version="v4"
    )
    assert cursor.statements[1][1] == ("v4", "tenant-a", "flow-dit", "v3")
    stale, _ = make_store([None])
    assert not stale.compare_and_swap(
        "flow-dit", expected_version="v2", new_version="v4"
    )


def test_tenant_id_is_required():
    with pytest.raises(ValueError, match="tenant_id"):
        PostgresActiveVersionStore(lambda: None, tenant_id="")
