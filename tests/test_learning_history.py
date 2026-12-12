from types import SimpleNamespace

import pytest

from core24k.auth.session import PrincipalContext, TenantScope
from core24k.data.cognitive_experiences import CognitiveExperienceCorpus, CognitiveTrainingExample
from core24k.profiles.access import ProfilePrincipal
from core24k.training.learning_history import (
    InMemoryLearningCycleLedger, corpus_fingerprint, make_learning_cycle_record,
)


def context(tenant="tenant-a"):
    return PrincipalContext(
        principal=ProfilePrincipal(user_id=tenant, is_admin=False),
        tenant=TenantScope(tenant), issuer="issuer",
        audience="24k-tests", expires_at=2_000_000_000,
    )


def corpus(text="owned experience"):
    result = CognitiveExperienceCorpus()
    result.add(CognitiveTrainingExample(
        example_id="experience-1", group_id="group-1", text=text,
        action_id="observe", value_target=0.5, source="owned",
        license_id="license:owned", rights_verified=True,
    ))
    return result


def learning(promoted=True):
    metrics = SimpleNamespace(
        examples=4, action_accuracy=0.75, value_mae=0.2, value_rmse=0.3,
        per_action_accuracy=(("observe", 0.75, 4),),
    )
    return SimpleNamespace(promotion=SimpleNamespace(
        promoted=promoted, reasons=() if promoted else ("no measurable gain",),
        baseline_sha256="a" * 64, candidate_sha256="b" * 64,
        baseline=metrics, candidate=metrics,
    ))


def test_dataset_fingerprint_is_deterministic_and_sensitive_to_content():
    assert corpus_fingerprint(corpus()) == corpus_fingerprint(corpus())
    assert corpus_fingerprint(corpus()) != corpus_fingerprint(corpus("different owned experience"))


def test_learning_cycle_history_records_rejection_without_artifact():
    record = make_learning_cycle_record(
        context=context(), model_id="core", candidate_version="v1",
        corpus=corpus(), learning=learning(False), registered_artifact_ref=None,
    )
    assert record.status == "candidate_rejected"
    assert record.example_ids == ("experience-1",)
    assert record.rejection_reasons == ("no measurable gain",)
    ledger = InMemoryLearningCycleLedger()
    ledger.append(record, context=context())
    assert ledger.list(context=context(), model_id="core") == (record,)


def test_learning_cycle_history_records_only_registered_promoted_candidate():
    record = make_learning_cycle_record(
        context=context(), model_id="core", candidate_version="v2",
        corpus=corpus(), learning=learning(True),
        registered_artifact_ref="private/model/checkpoint.pt",
    )
    assert record.status == "candidate_registered"
    ledger = InMemoryLearningCycleLedger()
    ledger.append(record, context=context())
    assert ledger.list(context=context()) == (record,)


def test_learning_cycle_history_rejects_tenant_mismatch_and_duplicate_id():
    record = make_learning_cycle_record(
        context=context(), model_id="core", candidate_version="v1",
        corpus=corpus(), learning=learning(False), registered_artifact_ref=None,
    )
    ledger = InMemoryLearningCycleLedger()
    with pytest.raises(PermissionError, match="tenant mismatch"):
        ledger.append(record, context=context("tenant-b"))
    ledger.append(record, context=context())
    with pytest.raises(ValueError, match="already exists"):
        ledger.append(record, context=context())
    assert ledger.list(context=context("tenant-b")) == ()



def test_learning_cycle_record_keeps_sorted_experience_ids_for_incremental_replay():
    dataset = corpus()
    dataset.add(CognitiveTrainingExample(
        example_id="experience-2", group_id="group-2", text="Second owned event.",
        action_id="observe", value_target=0.25, source="owned",
        license_id="license:owned", rights_verified=True,
    ))
    record = make_learning_cycle_record(
        context=context(), model_id="core", candidate_version="v3",
        corpus=dataset, learning=learning(False), registered_artifact_ref=None,
    )
    assert record.example_ids == ("experience-1", "experience-2")
