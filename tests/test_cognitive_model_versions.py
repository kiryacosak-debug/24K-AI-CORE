from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
import torch

from core24k.auth.session import PrincipalContext, TenantScope
from core24k.profiles.access import ProfilePrincipal
from core24k.registry.versions import InMemoryCognitiveModelVersionRepository
from core24k.training.evaluation import CognitiveEvaluationMetrics
from core24k.training.promotion import PromotionResult
from core24k.models.cognitive_core import NativeCognitiveCore


def context(subject="owner-a"):
    return PrincipalContext(
        principal=ProfilePrincipal(user_id=subject, is_admin=True),
        tenant=TenantScope(subject), issuer="issuer", audience="audience", expires_at=2_000_000_000,
    )


def promotion():
    model=NativeCognitiveCore(vocab_size=16,width=8,depth=1,heads=2,
                              max_sequence_length=8,num_actions=2)
    digest="a"*64
    metrics=CognitiveEvaluationMetrics(
        examples=4,action_accuracy=0.75,value_mae=0.2,value_rmse=0.3,
        per_action_accuracy=(("left",0.5,2),("right",1.0,2)),
    )
    from core24k.training.promotion import state_dict_sha256
    actual=state_dict_sha256(model)
    return PromotionResult(True,model,metrics,metrics,actual,actual,())


def test_register_activate_and_rollback_preserve_immutable_versions():
    repo=InMemoryCognitiveModelVersionRepository()
    ctx=context()
    first=promotion()
    repo.register_promoted("24k-cognitive","1.0.0","models/24k/1.0.0.pt",first,ctx)
    repo.activate("24k-cognitive","1.0.0",reason="initial validated release",context=ctx)
    second=promotion()
    # A distinct candidate hash is required to represent a new model state.
    with torch.no_grad():
        second.active_model.token_embedding.weight[0,0].add_(0.25)
    from core24k.training.promotion import state_dict_sha256
    second=PromotionResult(True,second.active_model,second.baseline,second.candidate,
                           second.baseline_sha256,state_dict_sha256(second.active_model),())
    repo.register_promoted("24k-cognitive","1.1.0","models/24k/1.1.0.pt",second,ctx)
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
        repo.register_promoted("24k-cognitive","1.0.0","models/24k/model.pt",rejected,context())


def test_artifact_reference_rejects_urls_and_path_traversal():
    repo=InMemoryCognitiveModelVersionRepository()
    with pytest.raises(ValueError,match="private relative storage key"):
        repo.register_promoted("24k-cognitive","1.0.0","https://example.com/model.pt",promotion(),context())
    with pytest.raises(ValueError,match="private relative storage key"):
        repo.register_promoted("24k-cognitive","1.0.0","../../outside.pt",promotion(),context())


def test_versions_are_tenant_isolated():
    repo=InMemoryCognitiveModelVersionRepository()
    repo.register_promoted("24k-cognitive","1.0.0","models/24k/1.0.0.pt",promotion(),context("owner-a"))
    assert repo.list_versions("24k-cognitive",context("owner-b"))==()
    with pytest.raises(LookupError):
        repo.get_active("24k-cognitive",context("owner-b"))
