from datetime import datetime, timezone

import pytest

from core24k.auth.session import PrincipalContext, TenantScope
from core24k.cognition.beliefs import Proposition
from core24k.cognition.cycle import CognitiveCycle
from core24k.cognition.symbolic import WorldState
from core24k.data.cognitive_experiences import ActionOntology
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.profiles.access import ProfilePrincipal
from core24k.registry.lifecycle import CognitiveModelRuntime
from core24k.registry.versions import InMemoryCognitiveModelVersionRepository
from core24k.storage.private_assets import InMemoryPrivateObjectStore
from core24k.tokenization import NativeBPETokenizer
from core24k.training.evaluation import CognitiveEvaluationMetrics
from core24k.training.promotion import PromotionResult, state_dict_sha256
from core24k.cognition.system import NativeCognitiveSystem


def ctx(tenant="tenant-x"):
    return PrincipalContext(
        principal=ProfilePrincipal(user_id=tenant, is_admin=True),
        tenant=TenantScope(tenant), issuer="test", audience="test",
        expires_at=2_000_000_000,
    )


def native_model():
    return NativeCognitiveCore(
        vocab_size=300, width=8, depth=1, heads=2,
        max_sequence_length=32, num_actions=2,
    )


def promotion(model):
    metrics = CognitiveEvaluationMetrics(
        examples=4, action_accuracy=0.5, value_mae=0.3, value_rmse=0.4,
        per_action_accuracy=(("wait", 0.5, 4),),
    )
    digest = state_dict_sha256(model)
    return PromotionResult(True, model, metrics, metrics, digest, digest, ())


def make_system(context=None):
    context = context or ctx()
    objects = InMemoryPrivateObjectStore()
    registry = InMemoryCognitiveModelVersionRepository()
    runtime = CognitiveModelRuntime(
        store=objects, registry=registry, context=context,
        model_factory=lambda record: native_model(),
    )
    candidate = native_model()
    runtime.stage_candidate(
        model_id="brain", version="1.0.0", promotion=promotion(candidate),
    )
    runtime.activate("brain", "1.0.0", reason="initial", expected_active_version=None)
    tokenizer = NativeBPETokenizer()
    return NativeCognitiveSystem(
        runtime=runtime, model_id="brain", tokenizer=tokenizer,
        ontology=ActionOntology("actions-v1", ("wait", "continue")),
        cycle=CognitiveCycle(),
    )


def test_native_system_runs_neural_reasoning_and_symbolic_planning():
    system = make_system()
    proposition = Proposition("door", "state", "open")
    result = system.reason(
        "The door is open.",
        context=ctx(),
        known_propositions=(proposition,),
        goals=(proposition,),
        actions=(),
        plan_id="plan-1",
        strategy_id="native-v1",
        created_at=datetime.now(timezone.utc),
    )
    assert result.model_version == "1.0.0"
    assert result.plan.plan.reached_goal
    assert len(result.action_probabilities) == 2


def test_system_rejects_cross_tenant_context_before_reasoning():
    system = make_system()
    with pytest.raises(PermissionError, match="outside the authenticated tenant"):
        system.reason(
            "Do not cross tenant boundaries.",
            context=ctx("tenant-y"),
            known_propositions=(),
            goals=(),
            actions=(),
            plan_id="plan-2",
            strategy_id="native-v1",
        )


def test_system_status_reports_live_native_subsystems():
    system = make_system()
    status = system.status()
    assert status.active_version == "1.0.0"
    assert status.symbolic_planning
    assert status.evidence_ledger
    assert status.execution_feedback
    assert status.forecast_calibration
    assert not status.durable_associative_memory
