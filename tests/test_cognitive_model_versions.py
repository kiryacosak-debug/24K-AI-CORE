from core24k.auth.session import PrincipalContext, TenantScope
from core24k.profiles.access import ProfilePrincipal
from core24k.registry.versions import (
    ConcurrentActivationError, InMemoryCognitiveModelVersionRepository,
)
from core24k.training.evaluation import CognitiveEvaluationMetrics
from core24k.training.promotion import PromotionResult, state_dict_sha256
from core24k.models.cognitive_core import NativeCognitiveCore
import pytest
import torch


def context(subject="owner-a"):
    return PrincipalContext(
        principal=ProfilePrincipal(user_id=subject, is_admin=True),
        tenant=TenantScope(subject), issuer="issuer", audience="audience", expires_at=2_000_000_000,
    )


def promotion():
    model=NativeCognitiveCore(vocab_size=16,width=8,depth=1,heads=2,
                              max_sequence_length=8,num_actions=2)
    metrics=CognitiveEvaluationMetrics(
        examples=4,action_accuracy=0.75,value_mae=0.2,value_rmse=0.3,
        per_action_accuracy=(("left",0.5,2),("right",1.0,2)),
    )
    actual=state_dict_sha256(model)
    return PromotionResult(True,model,metrics,metrics,actual,actual,())


def register(repo, version, result, ctx):
    return repo.register_promoted(
        "24k-cognitive", version, f"models/24k/{version}.pt",
        "b"*64, result, ctx,
    )


def test_register_activate_and_rollback_preserve_immutable_versions():
    repo=InMemoryCognitiveModelVersionRepository()
    ctx=context()
    first=promotion()
    register(repo,"1.0.0",first,ctx)
    first_event=repo.activate("24k-cognitive","1.0.0",reason="initial validated release",context=ctx)
    assert first_event.previous_version is None
    second=promotion()
    with torch.no_grad():
        next(second.active_model.parameters()).flatten()[0].add_(0.25)
    second=PromotionResult(True,second.active_model,second.baseline,second.candidate,
                           second.baseline_sha256,state_dict_sha256(second.active_model),())
    register(repo,"1.1.0",second,ctx)
    repo.activate("24k-cognitive","1.1.0",reason="improved held-out result",context=ctx)
    assert repo.get_active("24k-cognitive",ctx).version=="1.1.0"
    event=repo.rollback("24k-cognitive","1.0.0",reason="regression detected",context=ctx)
    assert event.action=="rollback"
    assert event.previous_version=="1.1.0"
    assert repo.get_active("24k-cognitive",ctx).version=="1.0.0"
    assert len(repo.list_versions("24k-cognitive",ctx))==2
    assert [e.action for e in repo.history("24k-cognitive",ctx)]==["activate","activate","rollback"]


def test_rejected_candidate_cannot_be_registered():
    repo=InMemoryCognitiveModelVersionRepository()
    result=promotion()
    rejected=PromotionResult(False,result.active_model,result.baseline,result.candidate,
                             result.baseline_sha256,result.candidate_sha256,
                             ("candidate did not demonstrate a measurable improvement",))
    with pytest.raises(PermissionError,match="passed promotion gates"):
        register(repo,"1.0.0",rejected,context())


def test_artifact_reference_rejects_urls_and_path_traversal():
    repo=InMemoryCognitiveModelVersionRepository()
    result=promotion()
    with pytest.raises(ValueError,match="private relative storage key"):
        repo.register_promoted("24k-cognitive","1.0.0","https://example.com/model.pt","b"*64,result,context())
    with pytest.raises(ValueError,match="private relative storage key"):
        repo.register_promoted("24k-cognitive","1.0.0","../../outside.pt","b"*64,result,context())


def test_checkpoint_hash_is_distinct_from_in_memory_state_hash():
    repo=InMemoryCognitiveModelVersionRepository()
    result=promotion()
    record=register(repo,"1.0.0",result,context())
    assert record.checkpoint_sha256=="b"*64
    assert record.candidate_sha256==state_dict_sha256(result.active_model)
    assert record.checkpoint_sha256 != record.candidate_sha256


def test_versions_are_tenant_isolated():
    repo=InMemoryCognitiveModelVersionRepository()
    register(repo,"1.0.0",promotion(),context("owner-a"))
    assert repo.list_versions("24k-cognitive",context("owner-b"))==()
    with pytest.raises(LookupError):
        repo.get_active("24k-cognitive",context("owner-b"))



def test_compare_and_swap_rejects_stale_concurrent_activation():
    repo = InMemoryCognitiveModelVersionRepository()
    ctx = context()
    first = promotion()
    second = promotion()
    register(repo, "1.0.0", first, ctx)
    register(repo, "1.1.0", second, ctx)
    repo.activate(
        "24k-cognitive", "1.0.0", reason="initial", context=ctx,
        expected_active_version=None,
    )
    repo.activate(
        "24k-cognitive", "1.1.0", reason="expected update", context=ctx,
        expected_active_version="1.0.0",
    )
    with pytest.raises(ConcurrentActivationError, match="active version changed"):
        repo.activate(
            "24k-cognitive", "1.0.0", reason="stale writer", context=ctx,
            expected_active_version="1.0.0",
        )
    assert repo.get_active("24k-cognitive", ctx).version == "1.1.0"
    assert len(repo.history("24k-cognitive", ctx)) == 2
