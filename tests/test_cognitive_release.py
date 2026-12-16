from types import SimpleNamespace

import pytest

from core24k.auth.session import PrincipalContext, TenantScope
from core24k.cognition.release import CognitiveLearningRelease
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.profiles.access import ProfilePrincipal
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


def learning_result(model, promoted=True):
    metrics = CognitiveEvaluationMetrics(
        examples=4, action_accuracy=0.75, value_mae=0.2, value_rmse=0.3,
        per_action_accuracy=(("left", 0.5, 2), ("right", 1.0, 2)),
    )
    digest = state_dict_sha256(model)
    promotion = PromotionResult(
        promoted, model, metrics, metrics, digest, digest,
        () if promoted else ("candidate did not improve",),
    )
    return SimpleNamespace(promotion=promotion)


class FakeCycle:
    def __init__(self, result):
        self.result = result

    def learn_from_corpus(self, *args, **kwargs):
        return self.result


def test_release_registers_and_activates_only_after_approved_promotion():
    candidate = model()
    registry = InMemoryCognitiveModelVersionRepository()
    service = CognitiveLearningRelease(
        cycle=FakeCycle(learning_result(candidate)),
        checkpoint_store=InMemoryPrivateObjectStore(),
        version_registry=registry,
    )
    result = service.run(
        model(), object(), ontology=object(), device="cpu", context=context(),
        model_id="24k-cognitive", version="1.0.0",
        activate=True, expected_active_version=None,
    )
    assert result.registered_version.version == "1.0.0"
    assert result.activation.active_version == "1.0.0"
    assert registry.get_active("24k-cognitive", context()).version == "1.0.0"


def test_rejected_candidate_never_reaches_checkpoint_store_or_registry():
    store = InMemoryPrivateObjectStore()
    registry = InMemoryCognitiveModelVersionRepository()
    service = CognitiveLearningRelease(
        cycle=FakeCycle(learning_result(model(), promoted=False)),
        checkpoint_store=store, version_registry=registry,
    )
    result = service.run(
        model(), object(), ontology=object(), device="cpu", context=context(),
        model_id="24k-cognitive", version="1.0.0",
    )
    assert result.registered_version is None
    assert result.activation is None
    assert store.objects == {}
    assert registry.list_versions("24k-cognitive", context()) == ()


def test_activation_requires_expected_version_to_prevent_stale_writes():
    service = CognitiveLearningRelease(
        cycle=FakeCycle(learning_result(model())),
        checkpoint_store=InMemoryPrivateObjectStore(),
        version_registry=InMemoryCognitiveModelVersionRepository(),
    )
    with pytest.raises(ValueError, match="expected_active_version"):
        service.run(
            model(), object(), ontology=object(), device="cpu", context=context(),
            model_id="24k-cognitive", version="1.0.0", activate=True,
        )
