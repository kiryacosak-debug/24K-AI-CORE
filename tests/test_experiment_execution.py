import pytest
import torch

from core24k.auth.session import PrincipalContext, TenantScope
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.profiles.access import ProfilePrincipal
from core24k.training.causal_memory import (
    ControlledExperimentProposal, InMemoryCausalLearningMemory,
)
from core24k.training.evaluation import CognitiveEvaluationMetrics
from core24k.training.promotion import PromotionResult
from core24k.training.experiment_execution import execute_controlled_experiment


def context():
    return PrincipalContext(
        principal=ProfilePrincipal(user_id="tenant-a", is_admin=False),
        tenant=TenantScope("tenant-a"), issuer="issuer", audience="24k-tests",
        expires_at=2_000_000_000,
    )


def metrics(action_accuracy, value_mae):
    return CognitiveEvaluationMetrics(
        examples=8, action_accuracy=action_accuracy, value_mae=value_mae,
        value_rmse=value_mae + 0.1, per_action_accuracy=(("observe", action_accuracy, 8),),
    )


def proposal(parameters=None):
    return ControlledExperimentProposal(
        proposed_parameters=parameters or {"epochs": 4, "learning_rate": 0.001},
        changed_parameter="epochs", matching_cycles=2, improved=2, regressed=0,
        mean_action_accuracy_delta=0.1, requires_human_approval=True,
        recommendation="test",
    )


def result(promoted=True):
    model = NativeCognitiveCore(
        vocab_size=512, width=16, depth=1, heads=4,
        max_sequence_length=32, num_actions=1,
    )
    return PromotionResult(
        promoted=promoted, active_model=model,
        baseline=metrics(0.5, 0.5), candidate=metrics(0.6, 0.4),
        baseline_sha256="a" * 64, candidate_sha256="b" * 64, reasons=(),
    )


def test_no_approval_means_no_execution_or_memory_write():
    memory = InMemoryCausalLearningMemory()
    called = []
    outcome = execute_controlled_experiment(
        context=context(), model_id="core", cycle_id="cycle-no",
        current_parameters={"epochs": 3, "learning_rate": 0.001},
        proposal=proposal(), benchmark_sha256="c" * 64,
        causal_memory=memory, approved=False,
        run_isolated_candidate=lambda *args: called.append(args),
    )
    assert outcome.executed is False
    assert called == []
    assert memory.for_benchmark(
        context=context(), model_id="core", benchmark_sha256="c" * 64,
    ) == ()


def test_approved_experiment_runs_and_records_only_completed_result():
    memory = InMemoryCausalLearningMemory()
    calls = []
    benchmark = "c" * 64
    outcome = execute_controlled_experiment(
        context=context(), model_id="core", cycle_id="cycle-yes",
        current_parameters={"epochs": 3, "learning_rate": 0.001},
        proposal=proposal(), benchmark_sha256=benchmark,
        causal_memory=memory, approved=True,
        run_isolated_candidate=lambda params, sha: (
            calls.append((params, sha)) or result(True)
        ),
    )
    assert outcome.executed is True
    assert outcome.outcome == "improved"
    assert outcome.promoted is True
    assert calls == [({"epochs": 4, "learning_rate": 0.001}, benchmark)]
    records = memory.for_benchmark(
        context=context(), model_id="core", benchmark_sha256=benchmark,
    )
    assert len(records) == 1
    assert records[0].outcome == "improved"
    assert records[0].intervention_parameters["epochs"] == 4


def test_rejects_proposal_that_changes_multiple_parameters_before_runner():
    memory = InMemoryCausalLearningMemory()
    called = []
    invalid = proposal({"epochs": 4, "learning_rate": 0.002})
    with pytest.raises(ValueError, match="exactly one"):
        execute_controlled_experiment(
            context=context(), model_id="core", cycle_id="cycle-invalid",
            current_parameters={"epochs": 3, "learning_rate": 0.001},
            proposal=invalid, benchmark_sha256="c" * 64,
            causal_memory=memory, approved=True,
            run_isolated_candidate=lambda *args: called.append(args),
        )
    assert called == []


def test_rejects_empty_or_changed_benchmark_results_without_memory_write():
    memory = InMemoryCausalLearningMemory()
    invalid_result = result(True)
    invalid_result = PromotionResult(
        promoted=True, active_model=invalid_result.active_model,
        baseline=metrics(0.5, 0.5),
        candidate=CognitiveEvaluationMetrics(0, 0.6, 0.4, 0.5, ()),
        baseline_sha256="a" * 64, candidate_sha256="b" * 64, reasons=(),
    )
    with pytest.raises(ValueError, match="same non-empty benchmark"):
        execute_controlled_experiment(
            context=context(), model_id="core", cycle_id="cycle-empty",
            current_parameters={"epochs": 3, "learning_rate": 0.001},
            proposal=proposal(), benchmark_sha256="c" * 64,
            causal_memory=memory, approved=True,
            run_isolated_candidate=lambda *args: invalid_result,
        )
    assert memory.for_benchmark(
        context=context(), model_id="core", benchmark_sha256="c" * 64,
    ) == ()



def test_native_executor_requires_approval_before_native_training():
    from dataclasses import asdict
    from core24k.data.cognitive_experiences import (
        ActionOntology, CognitiveExperienceCorpus, CognitiveTrainingExample,
    )
    from core24k.training.controlled_learning import ControlledLearningConfig
    from core24k.training.experiment_execution import execute_native_controlled_experiment
    from core24k.training.promotion import state_dict_sha256

    corpus = CognitiveExperienceCorpus()
    seed = "24k-controlled-learning-v1"
    # Populate enough independent groups to guarantee all deterministic splits.
    for index in range(120):
        corpus.add(CognitiveTrainingExample(
            example_id=f"example-{index}", group_id=f"group-{index}",
            text=f"Distinct owned training observation number {index}.",
            action_id="observe", value_target=float(index % 3),
            source="owned", license_id="license:owned", rights_verified=True,
        ))
    model = NativeCognitiveCore(
        vocab_size=512, width=16, depth=1, heads=4,
        max_sequence_length=32, num_actions=1,
    )
    config = ControlledLearningConfig(vocab_size=512, max_length=32)
    parameters = asdict(config)
    candidate = dict(parameters)
    candidate["batch_size"] = parameters["batch_size"] + 1
    memory = InMemoryCausalLearningMemory()
    before = state_dict_sha256(model)
    proposed = ControlledExperimentProposal(
        proposed_parameters=candidate, changed_parameter="batch_size",
        matching_cycles=2, improved=2, regressed=0,
        mean_action_accuracy_delta=0.1, requires_human_approval=True,
        recommendation="test",
    )
    outcome = execute_native_controlled_experiment(
        context=context(), model_id="core", cycle_id="native-no-approval",
        active_model=model, corpus=corpus,
        ontology=ActionOntology("actions", ("observe",)),
        device=torch.device("cpu"), current_config=config,
        proposal=proposed, causal_memory=memory, approved=False,
    )
    assert outcome.executed is False
    assert state_dict_sha256(model) == before
    benchmark = __import__(
        "core24k.training.learning_history", fromlist=["examples_fingerprint"]
    ).examples_fingerprint(corpus.split(seed=seed)["test"])
    assert memory.for_benchmark(
        context=context(), model_id="core", benchmark_sha256=benchmark,
    ) == ()



def test_native_executor_rejects_changing_the_benchmark_split_seed():
    from dataclasses import asdict
    from core24k.data.cognitive_experiences import (
        ActionOntology, CognitiveExperienceCorpus, CognitiveTrainingExample,
    )
    from core24k.training.controlled_learning import ControlledLearningConfig
    from core24k.training.experiment_execution import execute_native_controlled_experiment

    corpus = CognitiveExperienceCorpus()
    for index in range(120):
        corpus.add(CognitiveTrainingExample(
            example_id=f"seed-example-{index}", group_id=f"seed-group-{index}",
            text=f"Distinct split-seed observation {index}.", action_id="observe",
            value_target=float(index % 2), source="owned", license_id="license:owned",
            rights_verified=True,
        ))
    model = NativeCognitiveCore(
        vocab_size=512, width=16, depth=1, heads=4,
        max_sequence_length=32, num_actions=1,
    )
    config = ControlledLearningConfig(vocab_size=512, max_length=32)
    candidate = asdict(config)
    candidate["split_seed"] = "different-benchmark"
    invalid = ControlledExperimentProposal(
        proposed_parameters=candidate, changed_parameter="split_seed",
        matching_cycles=2, improved=2, regressed=0,
        mean_action_accuracy_delta=0.1, requires_human_approval=True,
        recommendation="test",
    )
    with pytest.raises(ValueError, match="cannot change split_seed"):
        execute_native_controlled_experiment(
            context=context(), model_id="core", cycle_id="split-seed-guard",
            active_model=model, corpus=corpus,
            ontology=ActionOntology("actions", ("observe",)),
            device=torch.device("cpu"), current_config=config,
            proposal=invalid, causal_memory=InMemoryCausalLearningMemory(),
            approved=True,
        )
