import pytest
import torch

from core24k.auth.session import PrincipalContext, TenantScope
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.profiles.access import ProfilePrincipal
from core24k.registry.cognitive_checkpoints import (
    load_active_cognitive_checkpoint,
    save_promoted_cognitive_checkpoint,
)
from core24k.registry.versions import InMemoryCognitiveModelVersionRepository
from core24k.storage.private_assets import InMemoryPrivateObjectStore
from core24k.training.evaluation import CognitiveEvaluationMetrics
from core24k.training.promotion import PromotionResult, state_dict_sha256


def context():
    return PrincipalContext(
        principal=ProfilePrincipal(user_id="member-1", is_admin=True),
        tenant=TenantScope("tenant-1"), issuer="issuer", audience="audience",
        expires_at=2_000_000_000,
    )


def model():
    return NativeCognitiveCore(
        vocab_size=16, width=8, depth=1, heads=2,
        max_sequence_length=8, num_actions=2,
    )


def approved(model):
    metrics = CognitiveEvaluationMetrics(
        examples=4, action_accuracy=0.75, value_mae=0.2, value_rmse=0.3,
        per_action_accuracy=(("left", 0.5, 2), ("right", 1.0, 2)),
    )
    digest = state_dict_sha256(model)
    return PromotionResult(True, model, metrics, metrics, digest, digest, ())


def test_promoted_checkpoint_round_trip_and_hash_verification():
    source = model()
    store = InMemoryPrivateObjectStore()
    registry = InMemoryCognitiveModelVersionRepository()
    ctx = context()
    record = save_promoted_cognitive_checkpoint(
        model_id="24k-cognitive", version="1.0.0",
        promotion=approved(source), store=store, registry=registry, context=ctx,
    )
    assert record.checkpoint_sha256 != record.candidate_sha256
    registry.activate("24k-cognitive", "1.0.0", reason="initial release", context=ctx)

    target = model()
    with torch.no_grad():
        for parameter in target.parameters():
            parameter.add_(0.5)
    loaded = load_active_cognitive_checkpoint(
        model_id="24k-cognitive", model=target, store=store, registry=registry, context=ctx,
    )
    assert loaded.version == "1.0.0"
    assert state_dict_sha256(target) == record.candidate_sha256


def test_tampered_checkpoint_is_rejected_before_model_load():
    source = model()
    store = InMemoryPrivateObjectStore()
    registry = InMemoryCognitiveModelVersionRepository()
    ctx = context()
    record = save_promoted_cognitive_checkpoint(
        model_id="24k-cognitive", version="1.0.0",
        promotion=approved(source), store=store, registry=registry, context=ctx,
    )
    registry.activate("24k-cognitive", "1.0.0", reason="initial release", context=ctx)
    original = store.objects[record.artifact_ref]
    store.objects[record.artifact_ref] = (original[0] + b"tamper", original[1])
    target = model()
    before = state_dict_sha256(target)
    with pytest.raises(PermissionError, match="checksum mismatch"):
        load_active_cognitive_checkpoint(
            model_id="24k-cognitive", model=target, store=store, registry=registry, context=ctx,
        )
    assert state_dict_sha256(target) == before


def test_unapproved_candidate_is_not_written():
    source = model()
    metrics = CognitiveEvaluationMetrics(
        examples=4, action_accuracy=0.5, value_mae=0.3, value_rmse=0.4,
        per_action_accuracy=(("left", 0.5, 2), ("right", 0.5, 2)),
    )
    digest = state_dict_sha256(source)
    rejected = PromotionResult(False, source, metrics, metrics, digest, digest, ("no improvement",))
    store = InMemoryPrivateObjectStore()
    with pytest.raises(PermissionError, match="promotion-approved"):
        save_promoted_cognitive_checkpoint(
            model_id="24k-cognitive", version="1.0.0", promotion=rejected,
            store=store, registry=InMemoryCognitiveModelVersionRepository(), context=context(),
        )
    assert store.objects == {}


def test_wrong_architecture_is_rejected():
    source = model()
    store = InMemoryPrivateObjectStore()
    registry = InMemoryCognitiveModelVersionRepository()
    ctx = context()
    record = save_promoted_cognitive_checkpoint(
        model_id="24k-cognitive", version="1.0.0",
        promotion=approved(source), store=store, registry=registry, context=ctx,
    )
    registry.activate("24k-cognitive", "1.0.0", reason="initial release", context=ctx)
    incompatible = NativeCognitiveCore(
        vocab_size=16, width=16, depth=1, heads=2,
        max_sequence_length=8, num_actions=2,
    )
    with pytest.raises(ValueError, match="architecture ID|architecture revision|configuration"):
        load_active_cognitive_checkpoint(
            model_id="24k-cognitive", model=incompatible,
            store=store, registry=registry, context=ctx,
        )



def test_state_hash_failure_does_not_mutate_serving_model():
    from dataclasses import replace

    source = model()
    store = InMemoryPrivateObjectStore()
    registry = InMemoryCognitiveModelVersionRepository()
    ctx = context()
    record = save_promoted_cognitive_checkpoint(
        model_id="24k-cognitive", version="1.0.0",
        promotion=approved(source), store=store, registry=registry, context=ctx,
    )
    registry._versions[(record.tenant_id, record.model_id, record.version)] = replace(
        record, candidate_sha256="0" * 64
    )
    registry.activate("24k-cognitive", "1.0.0", reason="initial", context=ctx)
    target = model()
    before = state_dict_sha256(target)
    with pytest.raises(PermissionError, match="state hash"):
        load_active_cognitive_checkpoint(
            model_id="24k-cognitive", model=target, store=store, registry=registry, context=ctx,
        )
    assert state_dict_sha256(target) == before
