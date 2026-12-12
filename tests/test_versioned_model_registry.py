from dataclasses import replace
from types import SimpleNamespace

import pytest

from core24k.evaluation.revision_gate import CandidateStatus, RevisionGateResult
from core24k.registry.promotion import (
    InMemoryActiveVersionStore,
    PromotionRequest,
)
from core24k.registry.versioned import VersionedModelRegistry


class FakeEngine:
    def __init__(self, model_id, version):
        self.info = SimpleNamespace(
            model_id=model_id,
            version=version,
            modality="image",
            tasks=(),
        )
        self.capabilities = SimpleNamespace(modality="image", tasks=())

    def supports(self, task):
        return False


def gate():
    return RevisionGateResult(
        CandidateStatus.ELIGIBLE, ("passed",), 0.1, 0.1, 0.0, 0.0, ("reasoning",)
    )


def test_versioned_registry_requires_registered_verified_candidate_before_promotion():
    active = InMemoryActiveVersionStore()
    registry = VersionedModelRegistry(active)
    request = PromotionRequest(
        model_id="native-core",
        candidate_id="candidate-v2",
        expected_active_version="v1",
        candidate_version="v2",
        checkpoint_sha256="a" * 64,
        evaluation_id="eval-2",
        gate_result=gate(),
        approved_by="operator",
        approval_id="approval-2",
    )
    with pytest.raises(LookupError, match="verified candidate"):
        registry.promote_candidate(request)


def test_versioned_registry_does_not_allow_initial_pointer_to_unknown_candidate():
    active = InMemoryActiveVersionStore()
    registry = VersionedModelRegistry(active)
    with pytest.raises(LookupError, match="registered and verified"):
        registry.register_initial_active("native-core", "v1")


def test_active_resolution_fails_closed_when_pointer_has_no_candidate():
    active = InMemoryActiveVersionStore()
    active.register_initial("native-core", "v1")
    registry = VersionedModelRegistry(active)
    with pytest.raises(LookupError, match="no registered verified engine"):
        registry.resolve_active("native-core", "image")
