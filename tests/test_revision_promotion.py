from dataclasses import replace

import pytest

from core24k.evaluation.revision_gate import (
    CandidateStatus,
    RevisionGateResult,
)
from core24k.registry.promotion import (
    ControlledPromoter,
    InMemoryActiveVersionStore,
    PromotionRequest,
)


def eligible_gate():
    return RevisionGateResult(
        CandidateStatus.ELIGIBLE,
        ("both held-out suites passed",),
        0.1, 0.08, 0.0, -0.01,
        ("reasoning", "recall"),
    )


def request(**changes):
    base = PromotionRequest(
        model_id="24k-cognitive",
        candidate_id="candidate-002",
        expected_active_version="v1",
        candidate_version="v2",
        checkpoint_sha256="a" * 64,
        evaluation_id="eval-2026-001",
        gate_result=eligible_gate(),
        approved_by="operator",
        approval_id="approval-001",
    )
    return replace(base, **changes)


def store():
    result = InMemoryActiveVersionStore()
    result.register_initial("24k-cognitive", "v1")
    return result


def test_promotes_only_after_gate_and_explicit_approval():
    active = store()
    record = ControlledPromoter(active).promote(request())
    assert record.previous_version == "v1"
    assert record.active_version == "v2"
    assert active.get_active("24k-cognitive") == "v2"
    assert record.approval_id == "approval-001"


@pytest.mark.parametrize("status", [
    CandidateStatus.REJECTED,
    CandidateStatus.INSUFFICIENT_EVIDENCE,
])
def test_rejected_or_unproven_candidate_never_promotes(status):
    active = store()
    gate = replace(eligible_gate(), status=status)
    with pytest.raises(PermissionError):
        ControlledPromoter(active).promote(request(gate_result=gate))
    assert active.get_active("24k-cognitive") == "v1"


def test_promotion_requires_explicit_approval_identity():
    active = store()
    with pytest.raises(ValueError, match="approved_by"):
        ControlledPromoter(active).promote(request(approved_by=""))
    assert active.get_active("24k-cognitive") == "v1"


def test_stale_candidate_cannot_replace_newer_active_version():
    active = store()
    active.compare_and_swap("24k-cognitive", expected_version="v1", new_version="v1.1")
    with pytest.raises(RuntimeError, match="re-evaluated"):
        ControlledPromoter(active).promote(request())
    assert active.get_active("24k-cognitive") == "v1.1"


def test_missing_task_coverage_and_invalid_checkpoint_hash_fail_closed():
    active = store()
    gate = replace(eligible_gate(), evaluated_tasks=())
    with pytest.raises(PermissionError, match="task coverage"):
        ControlledPromoter(active).promote(request(gate_result=gate))
    with pytest.raises(ValueError, match="SHA-256"):
        ControlledPromoter(active).promote(request(checkpoint_sha256="not-a-hash"))
    assert active.get_active("24k-cognitive") == "v1"


def test_unknown_model_has_no_active_version():
    active = InMemoryActiveVersionStore()
    with pytest.raises(LookupError):
        ControlledPromoter(active).promote(request())
