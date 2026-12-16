import pytest

from core24k.auth.session import PrincipalContext, TenantScope
from core24k.profiles.access import ProfilePrincipal
from core24k.training.causal_memory import (
    InMemoryCausalLearningMemory,
    intervention_fingerprint,
    make_intervention_record,
    summarize_precedents,
    propose_controlled_experiment,
)


def context(tenant="tenant-a"):
    return PrincipalContext(
        principal=ProfilePrincipal(user_id=tenant, is_admin=False),
        tenant=TenantScope(tenant), issuer="issuer", audience="24k-tests",
        expires_at=2_000_000_000,
    )


def record(ctx=None, **kwargs):
    return make_intervention_record(
        context=ctx or context(), model_id="native-core", cycle_id="cycle-1",
        benchmark_sha256="a" * 64, intervention_parameters={
            "epochs": 3, "learning_rate": 0.001, "replay": {"limit": 16},
        }, baseline_sha256="b" * 64, candidate_sha256="c" * 64,
        outcome="improved", action_accuracy_delta=0.1, **kwargs,
    )


def test_intervention_fingerprint_is_stable_across_mapping_order():
    first = intervention_fingerprint({"epochs": 3, "optimizer": {"lr": 0.01, "wd": 0.1}})
    second = intervention_fingerprint({"optimizer": {"wd": 0.1, "lr": 0.01}, "epochs": 3})
    assert first == second


def test_memory_retrieves_only_same_tenant_model_benchmark_and_intervention():
    memory = InMemoryCausalLearningMemory()
    item = record()
    memory.append(item, context=context())
    retrieved = memory.similar(
        context=context(), model_id="native-core", benchmark_sha256="a" * 64,
        intervention_sha256=item.intervention_sha256,
    )
    assert len(retrieved) == 1
    assert retrieved[0].event_id == item.event_id
    assert retrieved[0].event_sha256
    assert retrieved[0].previous_event_sha256 == "0" * 64
    assert memory.similar(
        context=context("tenant-b"), model_id="native-core", benchmark_sha256="a" * 64,
        intervention_sha256=item.intervention_sha256,
    ) == ()
    assert memory.similar(
        context=context(), model_id="other-model", benchmark_sha256="a" * 64,
        intervention_sha256=item.intervention_sha256,
    ) == ()
    assert memory.similar(
        context=context(), model_id="native-core", benchmark_sha256="d" * 64,
        intervention_sha256=item.intervention_sha256,
    ) == ()


def test_memory_rejects_cross_tenant_append_and_duplicate_event():
    memory = InMemoryCausalLearningMemory()
    item = record()
    with pytest.raises(PermissionError):
        memory.append(item, context=context("tenant-b"))
    memory.append(item, context=context())
    with pytest.raises(ValueError, match="already exists"):
        memory.append(item, context=context())
    duplicate_cycle = make_intervention_record(
        context=context(), model_id="native-core", cycle_id="cycle-1",
        benchmark_sha256="a" * 64, intervention_parameters={"epochs": 2},
        baseline_sha256="b" * 64, candidate_sha256="c" * 64, outcome="stable",
    )
    with pytest.raises(ValueError, match="cycle already exists"):
        memory.append(duplicate_cycle, context=context())


def test_precedent_summary_is_observational_not_causal():
    memory = InMemoryCausalLearningMemory()
    first = record()
    second = make_intervention_record(
        context=context(), model_id="native-core", cycle_id="cycle-2",
        benchmark_sha256="a" * 64,
        intervention_parameters={"epochs": 3, "learning_rate": 0.001, "replay": {"limit": 16}},
        baseline_sha256="b" * 64, candidate_sha256="c" * 64,
        outcome="regression", action_accuracy_delta=-0.04,
    )
    memory.append(first, context=context())
    memory.append(second, context=context())
    result = summarize_precedents(memory.similar(
        context=context(), model_id="native-core", benchmark_sha256="a" * 64,
        intervention_sha256=first.intervention_sha256,
    ))
    assert result.matching_cycles == 2
    assert result.improved == 1
    assert result.regressed == 1
    assert result.mean_action_accuracy_delta == pytest.approx(0.03)
    assert "do not establish causation" in result.interpretation


def test_invalid_parameters_and_metrics_are_rejected():
    with pytest.raises(ValueError, match="finite"):
        intervention_fingerprint({"learning_rate": float("nan")})
    with pytest.raises(ValueError, match="finite"):
        make_intervention_record(
            context=context(), model_id="native-core", cycle_id="cycle-1",
            benchmark_sha256="a" * 64, intervention_parameters={"epochs": 1},
            baseline_sha256="b" * 64, candidate_sha256="c" * 64,
            outcome="improved", action_accuracy_delta=float("inf"),
        )


def test_controlled_proposal_requires_repeated_success_and_changes_one_parameter():
    memory = InMemoryCausalLearningMemory()
    baseline = {"epochs": 3, "learning_rate": 0.001, "replay": 16}
    candidate = {"epochs": 4, "learning_rate": 0.001, "replay": 16}
    for cycle, delta in (("cycle-a", 0.04), ("cycle-b", 0.06)):
        memory.append(make_intervention_record(
            context=context(), model_id="native-core", cycle_id=cycle,
            benchmark_sha256="a" * 64, intervention_parameters=candidate,
            baseline_sha256="b" * 64, candidate_sha256="c" * 64,
            outcome="improved", action_accuracy_delta=delta,
        ), context=context())
    proposal = propose_controlled_experiment(
        baseline, memory.for_benchmark(
            context=context(), model_id="native-core", benchmark_sha256="a" * 64,
        ),
    )
    assert proposal.proposed_parameters == candidate
    assert proposal.changed_parameter == "epochs"
    assert proposal.matching_cycles == 2
    assert proposal.improved == 2
    assert proposal.requires_human_approval is True


def test_controlled_proposal_rejects_mixed_outcomes_or_multiple_parameter_changes():
    baseline = {"epochs": 3, "learning_rate": 0.001}
    records = tuple(make_intervention_record(
        context=context(), model_id="native-core", cycle_id=f"cycle-{i}",
        benchmark_sha256="a" * 64,
        intervention_parameters={"epochs": 4, "learning_rate": 0.002},
        baseline_sha256="b" * 64, candidate_sha256="c" * 64,
        outcome=outcome, action_accuracy_delta=delta,
    ) for i, (outcome, delta) in enumerate((
        ("improved", 0.1), ("improved", 0.1), ("regression", -0.02),
    )))
    proposal = propose_controlled_experiment(baseline, records)
    assert proposal.proposed_parameters is None
    assert proposal.requires_human_approval is True


def test_controlled_proposal_is_deterministic_and_does_not_infer_across_benchmarks():
    memory = InMemoryCausalLearningMemory()
    for i in range(2):
        memory.append(make_intervention_record(
            context=context(), model_id="native-core", cycle_id=f"cycle-{i}",
            benchmark_sha256="d" * 64,
            intervention_parameters={"epochs": 5, "learning_rate": 0.001},
            baseline_sha256="b" * 64, candidate_sha256="c" * 64,
            outcome="improved", action_accuracy_delta=0.1,
        ), context=context())
    records = memory.for_benchmark(
        context=context(), model_id="native-core", benchmark_sha256="a" * 64,
    )
    proposal = propose_controlled_experiment(
        {"epochs": 3, "learning_rate": 0.001}, records,
    )
    assert proposal.proposed_parameters is None


def test_memory_seals_events_into_verifiable_hash_chain():
    from dataclasses import replace
    from core24k.training.causal_memory import verify_intervention_history
    memory = InMemoryCausalLearningMemory()
    first = record()
    second = make_intervention_record(
        context=context(), model_id="native-core", cycle_id="cycle-2",
        benchmark_sha256="a" * 64, intervention_parameters={"epochs": 4},
        baseline_sha256="b" * 64, candidate_sha256="c" * 64,
        outcome="stable", action_accuracy_delta=0.0,
    )
    memory.append(first, context=context())
    memory.append(second, context=context())
    history = memory.for_benchmark(context=context(), model_id="native-core", benchmark_sha256="a" * 64)
    assert verify_intervention_history(history) is True
    assert history[1].previous_event_sha256 == history[0].event_sha256
    tampered = replace(history[0], outcome="regression")
    assert verify_intervention_history((tampered, history[1])) is False
