import pytest
import torch

from core24k.auth.session import PrincipalContext, TenantScope
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.profiles.access import ProfilePrincipal
from core24k.registry.lifecycle import CognitiveModelRuntime
from core24k.registry.versions import InMemoryCognitiveModelVersionRepository
from core24k.storage.private_assets import InMemoryPrivateObjectStore
from core24k.training.evaluation import CognitiveEvaluationMetrics
from core24k.training.promotion import PromotionResult, state_dict_sha256


def context(tenant="tenant-1", user="member-1"):
    return PrincipalContext(
        principal=ProfilePrincipal(user_id=user, is_admin=True),
        tenant=TenantScope(tenant), issuer="issuer", audience="audience",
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


def runtime(ctx=None):
    ctx = ctx or context()
    return CognitiveModelRuntime(
        store=InMemoryPrivateObjectStore(),
        registry=InMemoryCognitiveModelVersionRepository(),
        context=ctx,
        model_factory=lambda record: model(),
    )


def test_lifecycle_stages_preflights_activates_and_serves_native_checkpoint():
    service = runtime()
    candidate = model()
    record = service.stage_candidate(
        model_id="24k-cognitive", version="1.0.0", promotion=approved(candidate)
    )
    activation = service.activate(
        "24k-cognitive", "1.0.0", reason="initial approved release",
        expected_active_version=None,
    )
    assert activation.active_version == "1.0.0"
    active = service.resolve_active("24k-cognitive")
    assert active.record.checkpoint_sha256 == record.checkpoint_sha256
    assert state_dict_sha256(active.model) == record.candidate_sha256
    assert service.activation_history("24k-cognitive") == (activation,)


def test_failed_preflight_never_moves_active_pointer():
    service = runtime()
    service.stage_candidate(
        model_id="24k-cognitive", version="1.0.0", promotion=approved(model())
    )
    service.activate("24k-cognitive", "1.0.0", reason="first", expected_active_version=None)
    second = service.stage_candidate(
        model_id="24k-cognitive", version="2.0.0", promotion=approved(model())
    )
    service.store.objects[second.artifact_ref] = (b"tampered", "application/octet-stream")
    with pytest.raises(PermissionError, match="checksum"):
        service.activate(
            "24k-cognitive", "2.0.0", reason="must not activate",
            expected_active_version="1.0.0",
        )
    assert service.resolve_active("24k-cognitive").record.version == "1.0.0"


def test_rollback_preflights_and_restores_prior_checkpoint():
    service = runtime()
    first = service.stage_candidate(
        model_id="24k-cognitive", version="1.0.0", promotion=approved(model())
    )
    service.activate("24k-cognitive", "1.0.0", reason="first", expected_active_version=None)
    service.stage_candidate(
        model_id="24k-cognitive", version="2.0.0", promotion=approved(model())
    )
    service.activate(
        "24k-cognitive", "2.0.0", reason="upgrade",
        expected_active_version="1.0.0",
    )
    event = service.rollback(
        "24k-cognitive", "1.0.0", reason="restore known-good",
        expected_active_version="2.0.0",
    )
    assert event.action == "rollback"
    assert event.previous_version == "2.0.0"
    assert service.resolve_active("24k-cognitive").record.candidate_sha256 == first.candidate_sha256


def test_runtime_cannot_resolve_another_tenants_active_model():
    first = runtime(context("tenant-a"))
    first.stage_candidate(
        model_id="24k-cognitive", version="1.0.0", promotion=approved(model())
    )
    first.activate("24k-cognitive", "1.0.0", reason="tenant A", expected_active_version=None)
    other = CognitiveModelRuntime(
        store=first.store, registry=first.registry, context=context("tenant-b"),
        model_factory=lambda record: model(),
    )
    with pytest.raises(LookupError):
        other.resolve_active("24k-cognitive")
