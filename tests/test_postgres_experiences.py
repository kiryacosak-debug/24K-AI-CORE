from contextlib import contextmanager

import pytest

from core24k.auth.session import PrincipalContext, TenantScope
from core24k.data.cognitive_experiences import CognitiveTrainingExample
from core24k.data.persistent_experiences import (
    CognitiveExperienceStore, PostgresCognitiveExperienceStore,
    SQLiteCognitiveExperienceStore,
)
from core24k.profiles.access import ProfilePrincipal


def make_context(tenant="tenant-a"):
    return PrincipalContext(
        principal=ProfilePrincipal(user_id=tenant, is_admin=False),
        tenant=TenantScope(tenant), issuer="https://issuer.example",
        audience="24k-tests", expires_at=2_000_000_000,
    )


def make_example(example_id="pg-1", text="Postgres verified experience.", rights=True):
    return CognitiveTrainingExample(
        example_id=example_id, group_id="group-pg", text=text,
        action_id="inspect", value_target=1.0, source="owned-source",
        license_id="license:owned", rights_verified=rights,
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
            tenant, example_id, group_id, text, digest, action, target, outcome, source, license_id, rights, counterfactual, *payload = params
            key = (tenant, example_id)
            if key in self.database.records or (tenant, digest) in self.database.digests:
                raise ValueError("duplicate key violates unique constraint")
            self.database.records[key] = (
                example_id, group_id, text, action, target, outcome, source, license_id, rights,
                counterfactual,
            )
            self.database.digests.add((tenant, digest))
            self.database.states[key] = (
                "pending_memory" if "'pending_memory'" in normalized else "ready_for_training"
            )
            self.database.payloads[key] = (
                __import__("json").loads(payload[0]) if payload else {}
            )
        elif normalized.startswith("SELECT 1 FROM core_cognitive_experiences"):
            tenant, example_id, digest = params
            self.row = (1,) if (
                (tenant, example_id) in self.database.records
                or (tenant, digest) in self.database.digests
            ) else None
        elif normalized.startswith("UPDATE core_cognitive_experiences SET ingestion_state"):
            target, tenant, example_id, expected = params
            key = (tenant, example_id)
            if key in self.database.records and self.database.states[key] == expected:
                self.database.states[key] = target
                self.rowcount = 1
            else:
                self.rowcount = 0
        elif normalized.startswith("SELECT example_id, memory_payload, ingestion_state"):
            self.rows = [
                (key[1], self.database.payloads[key], state)
                for key, state in sorted(self.database.states.items())
                if key[0] == params[0] and state in ("pending_memory", "memory_committed")
            ]
        elif normalized.startswith("SELECT example_id, group_id, text") and "ingestion_state IN ('pending_memory','memory_committed')" in normalized:
            self.rows = [
                (*record, self.database.states[(tenant, record[0])])
                for (tenant, _), record in sorted(self.database.records.items())
                if tenant == params[0] and self.database.states[(tenant, record[0])] in ("pending_memory", "memory_committed")
            ]
        elif normalized.startswith("SELECT example_id, ingestion_state FROM core_cognitive_experiences"):
            self.rows = [
                (key[1], state) for key, state in self.database.states.items()
                if key[0] == params[0] and state in ("pending_memory", "memory_committed")
            ]
        elif normalized.startswith("SELECT COUNT(*) FROM core_cognitive_experiences"):
            self.row = (sum(
                1 for key in self.database.records
                if key[0] == params[0] and self.database.states[key] == "ready_for_training"
            ),)
        elif normalized.startswith("SELECT example_id, group_id, text"):
            self.rows = [
                record for (tenant, _), record in sorted(self.database.records.items())
                if tenant == params[0]
                and self.database.states[(tenant, record[0])] == "ready_for_training"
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
        self.states = {}
        self.payloads = {}
        self.tenant = None

    def connect(self):
        return FakeConnection(self)


def test_postgres_store_is_shared_and_tenant_scoped():
    database = FakeDatabase()
    store = PostgresCognitiveExperienceStore(database.connect)
    context = make_context()
    assert isinstance(store, CognitiveExperienceStore)
    store.append(make_example(), context=context)
    assert store.count(context=context) == 1
    assert store.load(context=context).examples() == (make_example(),)
    assert store.count(context=make_context("tenant-b")) == 0


def test_postgres_store_round_trips_observed_action_outcome():
    database = FakeDatabase()
    store = PostgresCognitiveExperienceStore(database.connect)
    context = make_context()
    original = CognitiveTrainingExample(
        example_id="pg-outcome", group_id="group-pg", text="Observed action result.",
        action_id="inspect", value_target=0.7, source="owned-source",
        license_id="license:owned", rights_verified=True,
        observed_action_outcome_value=-0.25,
    )
    store.append(original, context=context)
    loaded = store.load(context=context)
    assert loaded.examples() == (original,)


def test_postgres_store_rejects_canonical_duplicates():
    database = FakeDatabase()
    store = PostgresCognitiveExperienceStore(database.connect)
    context = make_context()
    store.append(make_example(), context=context)
    assert store.contains(make_example(text=" Postgres   verified experience. "), context=context)
    with pytest.raises(ValueError, match="duplicate"):
        store.append(make_example(example_id="pg-2"), context=context)


def test_postgres_store_requires_verified_rights():
    database = FakeDatabase()
    store = PostgresCognitiveExperienceStore(database.connect)
    with pytest.raises(PermissionError):
        store.append(make_example(rights=False), context=make_context())


def test_postgres_staged_experience_is_hidden_until_memory_is_committed():
    database = FakeDatabase()
    store = PostgresCognitiveExperienceStore(database.connect)
    context = make_context()
    example = make_example()
    store.stage(example, context=context)
    assert store.count(context=context) == 0
    assert store.pending_recovery(context=context) == (("pg-1", "pending_memory"),)
    store.mark_memory_committed("pg-1", context=context)
    assert store.pending_recovery(context=context) == (("pg-1", "memory_committed"),)
    store.mark_ready_for_training("pg-1", context=context)
    assert store.pending_recovery(context=context) == ()
    assert store.count(context=context) == 1
    assert store.load(context=context).examples() == (example,)


def test_postgres_lifecycle_rejects_missing_transition():
    store = PostgresCognitiveExperienceStore(FakeDatabase().connect)
    with pytest.raises(ValueError, match="cannot transition"):
        store.mark_ready_for_training("missing", context=make_context())


def test_sqlite_adapter_satisfies_shared_store_protocol(tmp_path):
    store = SQLiteCognitiveExperienceStore(tmp_path / "experiences.sqlite3")
    assert isinstance(store, CognitiveExperienceStore)



def test_recovery_finalizes_only_after_memory_reconciliation():
    database = FakeDatabase()
    store = PostgresCognitiveExperienceStore(database.connect)
    context = make_context()
    staged = make_example()
    store.stage(staged, context=context)
    assert store.recover_pending(
        context=context, reconcile_memory=lambda example: False
    ) == ()
    assert store.count(context=context) == 0
    assert store.recover_pending(
        context=context, reconcile_memory=lambda example: example == staged
    ) == ("pg-1",)
    assert store.count(context=context) == 1
    assert store.pending_recovery(context=context) == ()


def test_recovery_resumes_after_memory_commit_without_repeating_callback():
    database = FakeDatabase()
    store = PostgresCognitiveExperienceStore(database.connect)
    context = make_context()
    store.stage(make_example(), context=context)
    store.mark_memory_committed("pg-1", context=context)
    def must_not_run(_example):
        raise AssertionError("memory already committed; reconciliation must not repeat")
    assert store.recover_pending(context=context, reconcile_memory=must_not_run) == ("pg-1",)
    assert store.count(context=context) == 1



def test_recovery_replays_persisted_text_payload_through_native_memory():
    database = FakeDatabase()
    store = PostgresCognitiveExperienceStore(database.connect)
    context = make_context()
    example = make_example()
    payload = {
        "format_version": 1, "entry_id": "plan:prediction-7",
        "input_ids": [[11, 12, 13]], "attention_mask": [[True, True, True]],
        "source": "owned-source", "license_id": "license:owned",
        "salience": 0.8, "confidence": 0.9, "support_count": 1,
        "occurred_at": "2026-12-12T12:00:00+00:00", "visual_asset_refs": None,
    }
    store.stage(example, context=context, memory_payload=payload)
    calls = []
    class MemoryResult:
        action = type("Action", (), {"value": "retained"})()
    class Memory:
        def accept_experience(self, **kwargs):
            calls.append(kwargs)
            return MemoryResult()
    recovered = store.recover_pending_with_memory(
        context=context, model=object(), durable_memory=Memory()
    )
    assert recovered == ("pg-1",)
    assert len(calls) == 1
    assert calls[0]["entry_id"] == "plan:prediction-7"
    assert calls[0]["input_ids"].tolist() == [[11, 12, 13]]
    assert calls[0]["attention_mask"].tolist() == [[True, True, True]]
    assert calls[0]["visual_inputs"] is None
    assert store.count(context=context) == 1


def test_recovery_leaves_legacy_or_incomplete_outbox_payload_staged():
    database = FakeDatabase()
    store = PostgresCognitiveExperienceStore(database.connect)
    context = make_context()
    store.stage(make_example(), context=context)
    assert store.recover_pending_with_memory(
        context=context, model=object(), durable_memory=object()
    ) == ()
    assert store.count(context=context) == 0
    assert store.pending_recovery(context=context) == (("pg-1", "pending_memory"),)



def test_recovery_resolves_private_visual_asset_ids_before_native_memory():
    database = FakeDatabase()
    store = PostgresCognitiveExperienceStore(database.connect)
    context = make_context()
    example = make_example()
    payload = {
        "format_version": 1, "entry_id": "plan:visual-9",
        "input_ids": [[4, 5]], "attention_mask": [[True, True]],
        "source": "owned-source", "license_id": "license:owned",
        "salience": 0.8, "confidence": 0.9, "support_count": 1,
        "occurred_at": "2026-12-12T12:00:00+00:00",
        "visual_asset_refs": {"face_reference_id": "asset-face-123"},
    }
    store.stage(example, context=context, memory_payload=payload)
    calls, resolutions = [], []
    class MemoryResult:
        action = type("Action", (), {"value": "retained"})()
    class Memory:
        def accept_experience(self, **kwargs):
            calls.append(kwargs)
            return MemoryResult()
    def resolve(refs):
        resolutions.append(refs)
        return {"visual_inputs": {"identity": "resolved-native-identity-features"}}
    assert store.recover_pending_with_memory(
        context=context, model=object(), durable_memory=Memory(),
        resolve_visual_inputs=resolve,
    ) == ("pg-1",)
    assert resolutions == [{"face_reference_id": "asset-face-123"}]
    assert calls[0]["visual_inputs"] == {"identity": "resolved-native-identity-features"}


def test_recovery_keeps_visual_event_pending_without_private_asset_resolver():
    database = FakeDatabase()
    store = PostgresCognitiveExperienceStore(database.connect)
    context = make_context()
    payload = {
        "format_version": 1, "entry_id": "plan:visual-10",
        "input_ids": [[4, 5]], "source": "owned-source",
        "license_id": "license:owned", "salience": 0.8, "confidence": 0.9,
        "support_count": 1, "occurred_at": "2026-12-12T12:00:00+00:00",
        "visual_asset_refs": {"pose_reference_id": "asset-pose-456"},
    }
    store.stage(make_example(), context=context, memory_payload=payload)
    assert store.recover_pending_with_memory(
        context=context, model=object(), durable_memory=object()
    ) == ()
    assert store.count(context=context) == 0
