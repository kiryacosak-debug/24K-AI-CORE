from datetime import datetime, timezone

import pytest

from core24k.auth.session import PrincipalContext, TenantScope
from core24k.profiles.access import ProfilePrincipal
from core24k.data.cognitive_experiences import CognitiveExperienceCorpus, CognitiveTrainingExample
from core24k.data.persistent_experiences import SQLiteCognitiveExperienceStore


def context(subject):
    return PrincipalContext(
        principal=ProfilePrincipal(user_id=subject, is_admin=False),
        tenant=TenantScope(subject), issuer="https://issuer.example",
        audience="24k-tests", expires_at=2_000_000_000,
    )


def example(example_id="e1", text="A verified cognitive experience.", rights=True):
    return CognitiveTrainingExample(
        example_id=example_id, group_id="group-1", text=text,
        action_id="inspect", value_target=0.9, source="owned-monitor",
        license_id="license:owned", rights_verified=rights,
    )


def test_sqlite_experience_store_survives_reopen_and_is_tenant_scoped(tmp_path):
    path = tmp_path / "experiences.sqlite3"
    store = SQLiteCognitiveExperienceStore(path)
    store.append(example(), context=context("tenant-a"))
    reopened = SQLiteCognitiveExperienceStore(path)
    assert reopened.count(context=context("tenant-a")) == 1
    assert reopened.count(context=context("tenant-b")) == 0
    assert reopened.load(context=context("tenant-a")).examples() == (example(),)


def test_persistent_store_rejects_unverified_rights(tmp_path):
    store = SQLiteCognitiveExperienceStore(tmp_path / "experiences.sqlite3")
    with pytest.raises(PermissionError):
        store.append(example(rights=False), context=context("tenant-a"))
    assert store.count(context=context("tenant-a")) == 0


def test_persistent_store_rejects_duplicate_ids_and_canonical_text(tmp_path):
    store = SQLiteCognitiveExperienceStore(tmp_path / "experiences.sqlite3")
    store.append(example(), context=context("tenant-a"))
    with pytest.raises(ValueError, match="duplicate"):
        store.append(example(), context=context("tenant-a"))
    with pytest.raises(ValueError, match="duplicate"):
        store.append(example(example_id="e2", text="  A verified   cognitive experience.  "),
                     context=context("tenant-a"))


def test_corpus_append_is_transactional_and_round_trips(tmp_path):
    store = SQLiteCognitiveExperienceStore(tmp_path / "experiences.sqlite3")
    corpus = CognitiveExperienceCorpus()
    corpus.add(example("e1", "First unique experience."))
    corpus.add(example("e2", "Second unique experience."))
    assert store.append_corpus(corpus, context=context("tenant-a")) == 2
    assert store.load(context=context("tenant-a")).examples() == corpus.examples()


def test_store_requires_a_real_durable_filesystem_path():
    with pytest.raises(ValueError, match="filesystem database path"):
        SQLiteCognitiveExperienceStore(":memory:")


def test_sqlite_store_round_trips_observed_counterfactual_values_and_tenant_scope(tmp_path):
    path = tmp_path / "counterfactual.sqlite3"
    store = SQLiteCognitiveExperienceStore(path)
    observed = CognitiveTrainingExample(
        example_id="intervention-1", group_id="experiment-7",
        text="Two explicitly observed action outcomes.", action_id="inspect",
        value_target=0.1, source="owned-intervention-log",
        license_id="license:owned", rights_verified=True,
        counterfactual_action_values={"wait": -0.35, "turn": 0.8},
    )
    store.append(observed, context=context("tenant-a"))
    reopened = SQLiteCognitiveExperienceStore(path)
    restored = reopened.load(context=context("tenant-a")).examples()[0]
    assert restored.counterfactual_action_values == {"wait": -0.35, "turn": 0.8}
    assert reopened.load(context=context("tenant-b")).examples() == ()

def test_sqlite_store_round_trips_observed_counterfactual_values_and_tenant_scope(tmp_path):
    path = tmp_path / "counterfactual.sqlite3"
    store = SQLiteCognitiveExperienceStore(path)
    observed = CognitiveTrainingExample(
        example_id="intervention-1", group_id="experiment-7",
        text="Two explicitly observed action outcomes.", action_id="inspect",
        value_target=0.1, source="owned-intervention-log",
        license_id="license:owned", rights_verified=True,
        counterfactual_action_values={"wait": -0.35, "turn": 0.8},
    )
    store.append(observed, context=context("tenant-a"))
    reopened = SQLiteCognitiveExperienceStore(path)
    restored = reopened.load(context=context("tenant-a")).examples()[0]
    assert restored.counterfactual_action_values == {"wait": -0.35, "turn": 0.8}
    assert reopened.load(context=context("tenant-b")).examples() == ()
