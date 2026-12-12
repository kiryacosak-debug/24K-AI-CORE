import pytest
import torch

from core24k.auth.session import PrincipalContext, TenantScope
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.profiles.access import ProfilePrincipal
from core24k.registry.cognitive_checkpoints import save_promoted_cognitive_checkpoint
from core24k.registry.versions import InMemoryCognitiveModelVersionRepository
from core24k.runtime.cognitive_serving import CognitiveServingRuntime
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


def approved(candidate):
    metrics = CognitiveEvaluationMetrics(
        examples=4, action_accuracy=0.75, value_mae=0.2, value_rmse=0.3,
        per_action_accuracy=(("left", 0.5, 2), ("right", 1.0, 2)),
    )
    digest = state_dict_sha256(candidate)
    return PromotionResult(True, candidate, metrics, metrics, digest, digest, ())


def publish(store, registry, version):
    candidate = model()
    record = save_promoted_cognitive_checkpoint(
        model_id="24k-cognitive", version=version,
        promotion=approved(candidate), store=store, registry=registry, context=context(),
    )
    registry.activate(
        "24k-cognitive", version, reason="test activation", context=context(),
        expected_active_version=None if version == "1.0.0" else "1.0.0",
    )
    return record


def test_runtime_loads_verified_active_snapshot():
    store = InMemoryPrivateObjectStore()
    registry = InMemoryCognitiveModelVersionRepository()
    record = publish(store, registry, "1.0.0")
    runtime = CognitiveServingRuntime(
        model_factory=model, model_id="24k-cognitive",
        checkpoint_store=store, version_registry=registry,
    )
    with pytest.raises(RuntimeError, match="no verified"):
        runtime.snapshot()
    snapshot = runtime.reload_active(context=context())
    assert snapshot.version.version == "1.0.0"
    assert runtime.active_version() == "1.0.0"
    assert state_dict_sha256(snapshot.model) == record.candidate_sha256
    assert not snapshot.model.training


def test_failed_reload_keeps_previous_serving_snapshot():
    store = InMemoryPrivateObjectStore()
    registry = InMemoryCognitiveModelVersionRepository()
    first = publish(store, registry, "1.0.0")
    runtime = CognitiveServingRuntime(
        model_factory=model, model_id="24k-cognitive",
        checkpoint_store=store, version_registry=registry,
    )
    original = runtime.reload_active(context=context())
    second = save_promoted_cognitive_checkpoint(
        model_id="24k-cognitive", version="1.1.0",
        promotion=approved(model()), store=store, registry=registry, context=context(),
    )
    registry.activate(
        "24k-cognitive", "1.1.0", reason="new version", context=context(),
        expected_active_version="1.0.0",
    )
    stored = store.objects[second.artifact_ref]
    store.objects[second.artifact_ref] = (stored[0] + b"bad", stored[1])
    with pytest.raises(PermissionError, match="checksum mismatch"):
        runtime.reload_active(context=context())
    assert runtime.snapshot() is original
    assert runtime.active_version() == "1.0.0"
    assert first.version == "1.0.0"


def test_readers_keep_old_snapshot_after_successful_reload():
    store = InMemoryPrivateObjectStore()
    registry = InMemoryCognitiveModelVersionRepository()
    publish(store, registry, "1.0.0")
    runtime = CognitiveServingRuntime(
        model_factory=model, model_id="24k-cognitive",
        checkpoint_store=store, version_registry=registry,
    )
    old = runtime.reload_active(context=context())
    publish(store, registry, "1.1.0")
    new = runtime.reload_active(context=context())
    assert old is not new
    assert old.version.version == "1.0.0"
    assert new.version.version == "1.1.0"
    assert runtime.snapshot() is new
