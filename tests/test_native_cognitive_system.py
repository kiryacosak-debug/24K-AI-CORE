from types import SimpleNamespace
from datetime import datetime, timezone

import pytest

from core24k.auth.session import PrincipalContext, TenantScope
from core24k.cognition.beliefs import Evidence, Proposition
from core24k.cognition.projection import proposition_fact
from core24k.cognition.symbolic import ActionOperator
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
    # The neural policy may defer when calibrated confidence is below its
    # safety threshold; in that case no symbolic action is authorized.
    if result.decision_deferred:
        assert not result.plan.plan.reached_goal
        assert not result.plan.plan.actions
        assert not result.plan_recorded
    else:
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


def test_train_release_uses_the_serving_tokenizer_and_activates_only_gated_candidate(monkeypatch):
    from core24k.training.controlled_learning import ControlledLearningResult

    system = make_system()
    candidate = native_model()
    gated = promotion(candidate)
    captured = {}

    def learn(model, corpus, **kwargs):
        captured["tokenizer"] = kwargs["tokenizer"]
        captured["model"] = model
        return ControlledLearningResult(
            splits={"train": 3, "validation": 1, "test": 1},
            tokenizer_vocab_size=system.tokenizer.vocab_size,
            training_history=(),
            promotion=gated,
        )

    monkeypatch.setattr(system.cycle, "learn_from_corpus", learn)
    release = system.train_and_release(
        object(), context=ctx(), version="2.0.0", activate=True,
        expected_active_version="1.0.0",
    )
    assert release.promoted
    assert release.checkpoint.version == "2.0.0"
    assert release.activation.active_version == "2.0.0"
    assert captured["tokenizer"] is system.tokenizer
    assert captured["model"].architecture_id == candidate.architecture_id
    assert captured["model"] is not system.runtime.resolve_active("brain").model
    assert system.status().active_version == "2.0.0"


def test_rejected_learning_candidate_is_never_registered(monkeypatch):
    from core24k.training.controlled_learning import ControlledLearningResult
    from core24k.training.promotion import PromotionResult

    system = make_system()
    active = system.runtime.resolve_active("brain").model
    digest = state_dict_sha256(active)
    metrics = CognitiveEvaluationMetrics(
        examples=4, action_accuracy=0.5, value_mae=0.3, value_rmse=0.4,
        per_action_accuracy=(("wait", 0.5, 4),),
    )
    rejected = PromotionResult(
        False, active, metrics, metrics, digest, digest, ("no measurable gain",),
    )
    monkeypatch.setattr(
        system.cycle, "learn_from_corpus",
        lambda *args, **kwargs: ControlledLearningResult(
            splits={"train": 3, "validation": 1, "test": 1},
            tokenizer_vocab_size=system.tokenizer.vocab_size,
            training_history=(), promotion=rejected,
        ),
    )
    release = system.train_and_release(
        object(), context=ctx(), version="2.0.0", activate=True,
    )
    assert not release.promoted
    assert release.checkpoint is None
    assert release.activation is None
    assert system.status().active_version == "1.0.0"


def test_verified_experience_ingestion_requires_configured_durable_memory():
    system = make_system()
    proposition = Proposition("door", "state", "open")
    observation = system.observe(
        "unknown-plan",
        context=ctx(),
        outcome_id="outcome-1",
        observed_actions=(),
        final_state=WorldState(frozenset()),
        observed_at=datetime.now(timezone.utc),
        source="signed-observer",
        verified=False,
        provenance=None,
    ) if False else None
    with pytest.raises(RuntimeError, match="durable associative memory is not configured"):
        system.consolidate_verified_experience(
            observation, object(), object(), context=ctx(),
            input_ids=__import__("torch").tensor([[1, 2]]),
            occurred_at=datetime.now(timezone.utc),
        )


def test_training_candidate_isolated_from_active_model_when_promotion_is_rejected(monkeypatch):
    from core24k.training.controlled_learning import ControlledLearningResult
    from core24k.training.promotion import PromotionResult

    system = make_system()
    active = system.runtime.resolve_active("brain").model
    before = state_dict_sha256(active)
    metrics = CognitiveEvaluationMetrics(
        examples=4, action_accuracy=0.5, value_mae=0.3, value_rmse=0.4,
        per_action_accuracy=(("wait", 0.5, 4),),
    )
    rejected = PromotionResult(
        False, active, metrics, metrics, before, before, ("no measurable gain",),
    )
    captured = {}

    def learn(candidate, corpus, **kwargs):
        captured["candidate"] = candidate
        with __import__("torch").no_grad():
            next(candidate.parameters()).add_(1.0)
        return ControlledLearningResult(
            splits={"train": 3, "validation": 1, "test": 1},
            tokenizer_vocab_size=system.tokenizer.vocab_size,
            training_history=(), promotion=rejected,
        )

    monkeypatch.setattr(system.cycle, "learn_from_corpus", learn)
    release = system.train_and_release(
        object(), context=ctx(), version="2.0.0", activate=False,
    )
    assert not release.promoted
    assert captured["candidate"] is not active
    assert state_dict_sha256(active) == before
    assert system.status().active_version == "1.0.0"


def test_postgres_factory_wires_durable_memory_and_tenant_bound_forecast_store(tmp_path):
    from core24k.memory.persistent import PersistentAssociativeMemory
    from core24k.memory.postgres import PostgresNeuralMemoryRepository

    system = NativeCognitiveSystem.with_postgres_memory(
        runtime=make_system().runtime,
        model_id="brain",
        tokenizer=NativeBPETokenizer(),
        ontology=ActionOntology("actions-v1", ("wait", "continue")),
        context=ctx(),
        connection_factory=lambda: None,
        forecast_database_path=str(tmp_path / "forecasts.sqlite3"),
    )
    assert isinstance(system.cycle.associative_memory, PersistentAssociativeMemory)
    assert isinstance(system.cycle.associative_memory.repository, PostgresNeuralMemoryRepository)
    assert system.cycle.associative_memory.width == 8
    assert system.cycle.forecast_calibrator.store.database_path.endswith("forecasts.sqlite3")
    assert system.cycle.forecast_calibrator.context.tenant.tenant_id == "tenant-x"
    assert system.status().durable_associative_memory


def test_native_reasoning_fuses_rgb_image_and_video_clip_inputs():
    import torch

    system = make_system()
    proposition = Proposition("scene", "state", "observed")
    result = system.reason(
        "Describe the current scene and temporal change.",
        context=ctx(),
        known_propositions=(proposition,),
        goals=(proposition,),
        actions=(),
        plan_id="multimodal-plan",
        strategy_id="native-multimodal",
        images=torch.rand(1, 3, 16, 16),
        video_clips=torch.rand(1, 3, 4, 16, 16),
        semantic_node_features=torch.rand(1, 2, 8),
        semantic_edge_index=torch.tensor([[[0, 1]]]),
        semantic_relation_ids=torch.tensor([[3]]),
        semantic_node_mask=torch.tensor([[True, True]]),
        semantic_edge_mask=torch.tensor([[True]]),
    )
    assert result.model_version == "1.0.0"
    assert len(result.action_probabilities) == 2
    assert 0.0 <= result.decision_confidence <= 1.0


def test_native_system_generates_text_with_native_model_and_image_video_context():
    import torch

    system = make_system()
    result = system.generate(
        "A scene begins",
        context=ctx(),
        max_new_tokens=2,
        images=torch.rand(1, 3, 16, 16),
        video_clips=torch.rand(1, 3, 4, 16, 16),
        semantic_node_features=torch.rand(1, 2, 8),
        semantic_edge_index=torch.tensor([[[0, 1]]]),
        semantic_relation_ids=torch.tensor([[3]]),
        semantic_node_mask=torch.tensor([[True, True]]),
        semantic_edge_mask=torch.tensor([[True]]),
    )
    assert result.model_version == "1.0.0"
    assert result.generated_tokens <= 2
    assert isinstance(result.text, str)
    assert len(result.token_ids) == result.generated_tokens


def test_native_generation_rejects_context_from_another_tenant():
    system = make_system()
    with pytest.raises(PermissionError, match="outside the authenticated tenant"):
        system.generate("continue", context=ctx("tenant-y"), max_new_tokens=1)


def test_neural_action_forecasts_rank_routes_and_register_verified_feedback_link(monkeypatch):
    from dataclasses import replace
    import torch

    system = make_system()
    ready = Proposition("task", "state", "ready")
    done = Proposition("task", "state", "done")
    system.cycle.beliefs.add(
        Evidence(
            "ready-evidence", ready, "verified input", 0.99,
            datetime.now(timezone.utc), True, "signed-input",
        )
    )
    action = ActionOperator(
        "continue",
        frozenset({proposition_fact(ready)}),
        frozenset({proposition_fact(done)}),
    )
    model = system.runtime.resolve_active("brain").model
    original_forward = model.forward

    def confident_forward(*args, **kwargs):
        output = original_forward(*args, **kwargs)
        return replace(
            output,
            predicted_action_utilities=torch.tensor([[0.0, 0.9]], device=output.action_logits.device),
            predicted_action_confidences=torch.tensor([[0.5, 0.99]], device=output.action_logits.device),
            decision_confidence=torch.tensor([0.99], device=output.action_logits.device),
            decision_defer=torch.tensor([False], device=output.action_logits.device),
        )

    monkeypatch.setattr(model, "forward", confident_forward)
    result = system.reason(
        "The task is ready.",
        context=ctx(),
        known_propositions=(ready, done),
        goals=(done,),
        actions=(action,),
        plan_id="forecast-linked-plan",
        strategy_id="native-forecast",
        created_at=datetime.now(timezone.utc),
    )
    assert result.plan.plan.actions == ("continue",)
    assert result.plan_recorded
    assert system.cycle.forecast_calibrator.has_pending("forecast-linked-plan")


def test_verified_experience_cycle_automatically_consolidates_and_replans(monkeypatch):
    from types import SimpleNamespace
    import torch

    system = make_system()
    observation = object()
    memory_result = object()
    replanned = object()
    verified_outcome = SimpleNamespace(verified=True, provenance="signed-source")
    assessment = SimpleNamespace(
        status=SimpleNamespace(value="match"), outcome=verified_outcome,
    )
    monkeypatch.setattr(system, "observe", lambda *args, **kwargs: observation)
    monkeypatch.setattr(system.cycle.observer, "validate_observation", lambda item: assessment)
    calls = {}
    monkeypatch.setattr(
        system, "consolidate_verified_experience",
        lambda *args, **kwargs: calls.setdefault("memory", memory_result),
    )
    monkeypatch.setattr(
        system, "replan",
        lambda *args, **kwargs: calls.setdefault("replanned", replanned),
    )
    result = system.learn_from_observed_execution(
        "plan-verified",
        context=ctx(),
        outcome_id="outcome-verified",
        observed_actions=("continue",),
        final_state=WorldState(frozenset()),
        observed_at=datetime.now(timezone.utc),
        source="signed-observer",
        verified=True,
        provenance="signed-source",
        observed_value=0.75,
        error_reason="unspecified",
        corpus=object(),
        example=object(),
        input_ids=torch.tensor([[1, 2]]),
        occurred_at=datetime.now(timezone.utc),
        known_goals=(),
        actions=(),
    )
    assert result.observation is observation
    assert result.memory_result is memory_result
    assert result.replanned is replanned
    assert result.learned
    assert set(calls) == {"memory", "replanned"}


def test_unverified_experience_cycle_is_audited_but_never_learned(monkeypatch):
    from types import SimpleNamespace
    import torch

    system = make_system()
    observation = object()
    assessment = SimpleNamespace(
        status=SimpleNamespace(value="unverified"),
        outcome=SimpleNamespace(verified=False, provenance=None),
    )
    monkeypatch.setattr(system, "observe", lambda *args, **kwargs: observation)
    monkeypatch.setattr(system.cycle.observer, "validate_observation", lambda item: assessment)
    monkeypatch.setattr(
        system, "consolidate_verified_experience",
        lambda *args, **kwargs: pytest.fail("unverified outcome reached memory"),
    )
    monkeypatch.setattr(
        system, "replan",
        lambda *args, **kwargs: pytest.fail("unverified outcome changed the plan"),
    )
    result = system.learn_from_observed_execution(
        "plan-unverified",
        context=ctx(),
        outcome_id="outcome-unverified",
        observed_actions=(),
        final_state=WorldState(frozenset()),
        observed_at=datetime.now(timezone.utc),
        source="untrusted-observer",
        verified=False,
        provenance=None,
        observed_value=None,
        error_reason="unspecified",
        corpus=object(),
        example=object(),
        input_ids=torch.tensor([[1, 2]]),
        occurred_at=datetime.now(timezone.utc),
        known_goals=(),
        actions=(),
    )
    assert result.observation is observation
    assert result.memory_result is None
    assert result.replanned is None
    assert not result.learned


def test_converse_keeps_bounded_tenant_scoped_working_context(monkeypatch):
    system = make_system()
    captured = []

    def fake_generate(prompt, *, context, max_new_tokens=128, **kwargs):
        captured.append((prompt, context.tenant.tenant_id, max_new_tokens))
        return SimpleNamespace(text=f"native answer {len(captured)}")

    monkeypatch.setattr(system, "generate", fake_generate)
    first = system.converse(
        "Remember this request context.",
        context=ctx(), conversation_id="dialogue-a", max_new_tokens=3,
    )
    second = system.converse(
        "Continue from before.",
        context=ctx(), conversation_id="dialogue-a", max_new_tokens=3,
    )
    assert first.history_turns == 1
    assert second.history_turns == 2
    assert "user: Remember this request context." in captured[1][0]
    assert "assistant: native answer 1" in captured[1][0]
    assert captured[1][1:] == ("tenant-x", 3)
    other_system = make_system(ctx("tenant-y"))
    monkeypatch.setattr(other_system, "generate", fake_generate)
    other_system.converse(
        "Separate context.", context=ctx("tenant-y"),
        conversation_id="dialogue-a",
    )
    assert "Remember this request context." not in captured[2][0]


def test_converse_clear_is_tenant_scoped_and_validates_input(monkeypatch):
    system = make_system()
    monkeypatch.setattr(
        system, "generate",
        lambda prompt, **kwargs: SimpleNamespace(text="answer"),
    )
    system.converse("hello", context=ctx(), conversation_id="clear-me")
    other_system = make_system(ctx("tenant-y"))
    assert not other_system.clear_conversation(
        context=ctx("tenant-y"), conversation_id="clear-me",
    )
    assert system.clear_conversation(
        context=ctx(), conversation_id="clear-me",
    )
    assert not system.clear_conversation(
        context=ctx(), conversation_id="clear-me",
    )
    with pytest.raises(ValueError, match="message must be non-empty"):
        system.converse(" ", context=ctx(), conversation_id="bad")


def test_sqlite_conversation_memory_survives_system_restart_and_is_tenant_scoped(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from core24k.memory.conversation_persistence import SQLiteConversationStore
    database = tmp_path / "conversations.sqlite"
    first = make_system()
    first.conversation_store = SQLiteConversationStore(database)
    monkeypatch.setattr(first, "generate", lambda prompt, **kwargs: SimpleNamespace(text="answer one"))
    first.converse("remember across restart", context=ctx(), conversation_id="persisted")
    restarted = make_system()
    restarted.conversation_store = SQLiteConversationStore(database)
    captured = []
    monkeypatch.setattr(restarted, "generate",
        lambda prompt, **kwargs: (captured.append(prompt) or SimpleNamespace(text="answer two")))
    result = restarted.converse("continue after restart", context=ctx(), conversation_id="persisted")
    assert result.history_turns == 2
    assert "remember across restart" in captured[0]
    assert len(restarted.conversation_store.load(context=ctx(), conversation_id="persisted")) == 4
    assert restarted.conversation_store.load(context=ctx("tenant-y"), conversation_id="persisted") == ()


def test_sqlite_conversation_clear_removes_only_authenticated_tenant_scope(tmp_path):
    from core24k.memory.conversation_persistence import SQLiteConversationStore
    from core24k.cognition.system import CognitiveConversationTurn
    store = SQLiteConversationStore(tmp_path / "conversations.sqlite")
    now = datetime.now(timezone.utc)
    store.append((CognitiveConversationTurn("user", "private", now),),
                 context=ctx(), conversation_id="same-id")
    store.append((CognitiveConversationTurn("user", "other tenant", now),),
                 context=ctx("tenant-y"), conversation_id="same-id")
    assert store.clear(context=ctx(), conversation_id="same-id")
    assert store.load(context=ctx(), conversation_id="same-id") == ()
    assert len(store.load(context=ctx("tenant-y"), conversation_id="same-id")) == 1


def test_system_exposes_unified_memory_with_tenant_authorization():
    from core24k.cognition.beliefs import Evidence, Proposition
    from core24k.memory.semantic import Concept, SemanticRelation

    system = make_system()
    system.cycle.memory.add_concept(Concept("core", "24K Core", "system"))
    system.cycle.memory.add_concept(Concept("memory", "Memory", "module"))
    proposition = Proposition("24K Core", "contains", "Memory")
    system.cycle.memory.add_evidence(Evidence(
        "ev-core-memory", proposition, "verified-review", 0.9,
        datetime.now(timezone.utc),
    ))
    system.cycle.memory.add_evidence(Evidence(
        "ev-core-memory-conflict", proposition, "counter-review", 0.8,
        datetime.now(timezone.utc), supports=False,
    ))
    system.cycle.memory.add_relation(SemanticRelation(
        "rel-core-memory", "core", "contains", "memory",
        "verified-review", "ev-core-memory", True, "tenant-x:brain",
    ))

    hits = system.retrieve_unified_memory("24K Core memory", context=ctx())
    relation = next(item for item in hits if item.kind == "semantic_relation")
    assert relation.status == "contested"
    assert set(relation.evidence_ids) == {
        "ev-core-memory", "ev-core-memory-conflict",
    }
    with pytest.raises(PermissionError):
        system.retrieve_unified_memory("24K Core memory", context=ctx("tenant-y"))


def test_system_uses_tenant_model_scope_for_reusable_strategy_learning(monkeypatch):
    system = make_system()
    captured = {}
    sentinel = object()

    def fake_reason(text, **kwargs):
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(system.agent, "reason", fake_reason)
    result = system.reason(
        "Plan the next task.", context=ctx(),
        known_propositions=(), goals=(), actions=(),
        plan_id="one-off-task-938", strategy_id="native-policy",
    )
    assert result is sentinel
    assert captured["learning_context_ref"] == "tenant-x:brain"
    assert captured["learning_context_ref"] != "one-off-task-938"


def test_postgres_factory_restores_durable_action_learning_between_restarts(tmp_path):
    from core24k.learning.persistent_feedback import SQLiteLearningLedgerStore
    from datetime import timedelta

    context = ctx("tenant-persistent")
    db_path = str(tmp_path / "brain-memory.sqlite3")
    first = NativeCognitiveSystem.with_postgres_memory(
        runtime=make_system(context).runtime, model_id="brain",
        tokenizer=NativeBPETokenizer(),
        ontology=ActionOntology("actions-v1", ("wait", "continue")),
        context=context, connection_factory=lambda: None,
        forecast_database_path=db_path,
    )
    assert isinstance(first.feedback_store, SQLiteLearningLedgerStore)
    now = datetime.now(timezone.utc)
    first.cycle.record_action_feedback(
        "continue", prediction_id="durable-prediction", outcome_id="durable-outcome",
        expected_outcome="success", observed_outcome="success",
        created_at=now, observed_at=now + timedelta(seconds=1),
        source="verified-test", verified=True, provenance="signed-test",
        context_ref="tenant-persistent:brain",
        feedback_store=first.feedback_store, context=context,
    )

    restarted = NativeCognitiveSystem.with_postgres_memory(
        runtime=make_system(context).runtime, model_id="brain",
        tokenizer=NativeBPETokenizer(),
        ontology=ActionOntology("actions-v1", ("wait", "continue")),
        context=context, connection_factory=lambda: None,
        forecast_database_path=db_path,
    )
    performance = restarted.cycle.learning_ledger.performance(
        "continue", context_ref="tenant-persistent:brain",
    )
    assert performance.verified_count == 1
    assert restarted.feedback_store.count(context=context) == (1, 1)


def test_system_automatically_tokenizes_and_ingests_rights_verified_experience():
    system = make_system()
    captured = {}
    result = object()

    class MemoryIngestor:
        def accept_experience(self, **kwargs):
            captured.update(kwargs)
            return result

    system.cycle.associative_memory = MemoryIngestor()
    stored = system.ingest_experience(
        context=ctx(),
        entry_id="experience-1",
        content="A verified event occurred.",
        source="signed-observer",
        license_id="license:owned-data",
        rights_verified=True,
        occurred_at=datetime.now(timezone.utc),
    )
    assert stored is result
    assert captured["input_ids"].ndim == 2
    assert captured["input_ids"].shape[0] == 1
    assert system.tokenizer.decode(captured["input_ids"][0].tolist()) == "A verified event occurred."
    assert captured["attention_mask"].shape == captured["input_ids"].shape
    assert captured["model"] is system.runtime.resolve_active("brain").model
    assert captured["rights_verified"] is True


def test_system_refuses_unverified_experience_before_memory_write():
    system = make_system()
    calls = []
    system.cycle.associative_memory = SimpleNamespace(
        accept_experience=lambda **kwargs: calls.append(kwargs),
    )
    with pytest.raises(PermissionError, match="verified usage rights"):
        system.ingest_experience(
            context=ctx(), entry_id="unverified", content="unverified text",
            source="unknown", license_id="unknown", rights_verified=False,
        )
    assert calls == []


def test_system_experience_ingestion_is_tenant_scoped():
    system = make_system()
    system.cycle.associative_memory = SimpleNamespace(
        accept_experience=lambda **kwargs: pytest.fail("cross-tenant memory write"),
    )
    with pytest.raises(PermissionError, match="outside the authenticated tenant"):
        system.ingest_experience(
            context=ctx("tenant-y"), entry_id="cross-tenant",
            content="private", source="signed", license_id="license:test",
            rights_verified=True,
        )
