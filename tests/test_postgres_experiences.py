from contextlib import contextmanager

import pytest

from core24k.auth.session import PrincipalContext, TenantScope
from core24k.profiles.access import ProfilePrincipal
from core24k.data.cognitive_experiences import CognitiveTrainingExample
from core24k.data.persistent_experiences import (
    CognitiveExperienceStore, PostgresCognitiveExperienceStore,
    SQLiteCognitiveExperienceStore,
)


def make_context(tenant="tenant-a"):
    return PrincipalContext(
        principal=ProfilePrincipal(user_id=tenant, is_admin=False),
        tenant=TenantScope(tenant), issuer="https://issuer.example",
        audience="24k-tests", expires_at=2_000_000_000,
    )


def make_example(example_id="pg-1", text="Postgres verified experience."):
    return CognitiveTrainingExample(
        example_id=example_id, group_id="group-pg", text=text,
        action_id="inspect", value_target=1.0, source="owned-source",
        license_id="license:owned", rights_verified=True,
    )


class FakeCursor:
    def __init__(self, database):
        self.database = database
        self.row = None
        self.rows = []
        self.rowcount = -1

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, query, params=()):
        normalized = " ".join(query.split())
        if "set_config" in normalized:
            self.database.tenant = params[0]
        elif normalized.startswith("INSERT INTO core_cognitive_experiences"):
            tenant, example_id, group_id, text, digest, action, target, source, license_id, rights = params
            key = (tenant, example_id)
            if key in self.database.records or (tenant, digest) in self.database.digests:
                raise ValueError("duplicate key violates unique constraint")
            self.database.records[key] = (
                example_id, group_id, text, action, target, source, license_id, rights,
            )
            self.database.digests.add((tenant, digest))
        elif normalized.startswith("SELECT 1 FROM core_cognitive_experiences"):
            tenant, example_id, digest = params
            self.row = (1,) if (
                (tenant, example_id) in self.database.records
                or (tenant, digest) in self.database.digests
            ) else None
        elif normalized.startswith("SELECT COUNT(*) FROM core_cognitive_experiences"):
            self.row = (sum(1 for tenant, _ in self.database.records if tenant == params[0]),)
        elif normalized.startswith("SELECT example_id, group_id, text"):
            self.rows = [
                record for (tenant, _), record in sorted(self.database.records.items())
                if tenant == params[0]
            ]
        else:
            raise AssertionError(f"unexpected SQL: {normalized}")

    def fetchone(self):
        return self.row

    def fetchall(self):
        return self.rows


class FakeConnection:
    def __init__(self, database):
        self.database = database

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    @contextmanager
    def transaction(self):
        yield

    def cursor(self):
        return FakeCursor(self.database)


class FakeDatabase:
    def __init__(self):
        self.records = {}
        self.digests = set()
        self.tenant = None

    def connect(self):
        return FakeConnection(self)


def test_postgres_store_is_a_shared_store_implementation():
    database = FakeDatabase()
    store = PostgresCognitiveExperienceStore(database.connect)
    context = make_context()
    assert isinstance(store, CognitiveExperienceStore)
    store.append(make_example(), context=context)
    assert store.count(context=context) == 1
    assert store.load(context=context).examples() == (make_example(),)
    assert store.count(context=make_context("tenant-b")) == 0


def test_postgres_store_checks_canonical_duplicate_before_append():
    database = FakeDatabase()
    store = PostgresCognitiveExperienceStore(database.connect)
    context = make_context()
    store.append(make_example(), context=context)
    assert store.contains(make_example(text=" Postgres   verified experience. "), context=context)
    with pytest.raises(ValueError, match="duplicate"):
        store.append(make_example(example_id="pg-2", text="Postgres verified experience."), context=context)


def test_postgres_store_requires_verified_rights():
    database = FakeDatabase()
    store = PostgresCognitiveExperienceStore(database.connect)
    invalid = CognitiveTrainingExample(
        example_id="bad", group_id="g", text="No rights.", action_id="inspect",
        value_target=0.0, source="unknown", license_id="", rights_verified=False,
    )
    with pytest.raises(PermissionError):
        store.append(invalid, context=make_context())


def test_sqlite_adapter_satisfies_shared_store_protocol(tmp_path):
    store = SQLiteCognitiveExperienceStore(tmp_path / "experiences.sqlite3")
    assert isinstance(store, CognitiveExperienceStore)
