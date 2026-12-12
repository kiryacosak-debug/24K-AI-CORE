"""Approval-gated execution of a proposed single-variable learning experiment.

The supplied runner must train an isolated candidate and evaluate baseline and
candidate on the same immutable benchmark identified by its SHA-256 digest.
This module records only completed, validated results; it never activates a model.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Mapping

from core24k.auth.session import PrincipalContext
from .causal_memory import (
    CausalLearningMemory, ControlledExperimentProposal,
    intervention_fingerprint, make_intervention_record,
)
from .promotion import PromotionResult, PromotionPolicy
from .controlled_learning import ControlledLearningConfig, learn_and_promote
from .cognitive_loop import CognitiveTrainingConfig
from core24k.data.cognitive_experiences import ActionOntology, CognitiveExperienceCorpus
from core24k.models.cognitive_core import NativeCognitiveCore
from .learning_history import examples_fingerprint
import dataclasses
import torch


@dataclass(frozen=True)
class ControlledExperimentExecution:
    executed: bool
    promoted: bool | None
    changed_parameter: str | None
    outcome: str | None
    baseline_sha256: str | None
    candidate_sha256: str | None
    action_accuracy_delta: float | None
    value_mae_delta: float | None
    reason: str


def _single_change(
    baseline: Mapping[str, Any], candidate: Mapping[str, Any],
) -> str:
    if not isinstance(baseline, Mapping) or not baseline:
        raise ValueError("baseline parameters must be a non-empty mapping")
    if not isinstance(candidate, Mapping) or not candidate:
        raise ValueError("candidate parameters must be a non-empty mapping")
    keys = set(baseline) | set(candidate)
    changed = [key for key in keys if baseline.get(key) != candidate.get(key)]
    if len(changed) != 1:
        raise ValueError("controlled experiment must change exactly one top-level parameter")
    return changed[0]


def execute_controlled_experiment(
    *,
    context: PrincipalContext,
    model_id: str,
    cycle_id: str,
    current_parameters: Mapping[str, Any],
    proposal: ControlledExperimentProposal,
    benchmark_sha256: str,
    causal_memory: CausalLearningMemory,
    approved: bool,
    run_isolated_candidate: Callable[[Mapping[str, Any], str], PromotionResult],
) -> ControlledExperimentExecution:
    """Execute only after explicit approval and append the measured outcome.

    run_isolated_candidate(parameters, benchmark_sha256) is required to use the
    same frozen held-out benchmark for baseline and candidate evaluation.
    """
    if not isinstance(context, PrincipalContext):
        raise TypeError("authenticated PrincipalContext is required")
    if not isinstance(proposal, ControlledExperimentProposal):
        raise TypeError("proposal must be a ControlledExperimentProposal")
    if not isinstance(benchmark_sha256, str) or len(benchmark_sha256) != 64:
        raise ValueError("benchmark_sha256 must be a SHA-256 digest")
    try:
        int(benchmark_sha256, 16)
    except ValueError as exc:
        raise ValueError("benchmark_sha256 must be a SHA-256 digest") from exc
    if not callable(run_isolated_candidate):
        raise TypeError("run_isolated_candidate must be callable")
    if not approved:
        return ControlledExperimentExecution(
            False, None, proposal.changed_parameter, None, None, None, None, None,
            "Explicit human approval is required; no training or memory write occurred.",
        )
    if proposal.requires_human_approval is not True or proposal.proposed_parameters is None:
        raise ValueError("proposal is not executable or lacks a proposed configuration")
    changed = _single_change(current_parameters, proposal.proposed_parameters)
    if proposal.changed_parameter != changed:
        raise ValueError("proposal changed_parameter does not match its configuration")

    result = run_isolated_candidate(proposal.proposed_parameters, benchmark_sha256)
    if not isinstance(result, PromotionResult):
        raise TypeError("experiment runner must return a PromotionResult")
    baseline = result.baseline
    candidate = result.candidate
    if baseline.examples <= 0 or candidate.examples != baseline.examples:
        raise ValueError("baseline and candidate must use the same non-empty benchmark")
    if not all(math.isfinite(float(value)) for value in (
        baseline.action_accuracy, candidate.action_accuracy,
        baseline.value_mae, candidate.value_mae,
        baseline.value_rmse, candidate.value_rmse,
    )):
        raise ValueError("experiment metrics must be finite")
    if result.baseline_sha256 == result.candidate_sha256 and result.promoted:
        raise ValueError("an unchanged candidate cannot be promoted")

    action_delta = float(candidate.action_accuracy - baseline.action_accuracy)
    mae_delta = float(candidate.value_mae - baseline.value_mae)
    rmse_delta = float(candidate.value_rmse - baseline.value_rmse)
    if result.promoted:
        outcome = "improved"
    elif action_delta < 0 or mae_delta > 0 or rmse_delta > 0:
        outcome = "regression"
    else:
        outcome = "stable"

    record = make_intervention_record(
        context=context, model_id=model_id, cycle_id=cycle_id,
        benchmark_sha256=benchmark_sha256,
        intervention_parameters=proposal.proposed_parameters,
        baseline_parameters=current_parameters,
        baseline_sha256=result.baseline_sha256,
        candidate_sha256=result.candidate_sha256,
        outcome=outcome, action_accuracy_delta=action_delta,
        value_mae_delta=mae_delta, value_rmse_delta=rmse_delta,
    )
    causal_memory.append(record, context=context)
    return ControlledExperimentExecution(
        True, result.promoted, changed, outcome, result.baseline_sha256,
        result.candidate_sha256, action_delta, mae_delta,
        "Completed and recorded. Promotion status does not activate or replace the live model.",
    )



def execute_native_controlled_experiment(
    *,
    context: PrincipalContext,
    model_id: str,
    cycle_id: str,
    active_model: NativeCognitiveCore,
    corpus: CognitiveExperienceCorpus,
    ontology: ActionOntology,
    device: torch.device,
    current_config: ControlledLearningConfig,
    proposal: ControlledExperimentProposal,
    causal_memory: CausalLearningMemory,
    approved: bool,
    promotion_policy: PromotionPolicy = PromotionPolicy(),
) -> ControlledExperimentExecution:
    """Run an approved proposal through the native trainer and held-out gate.

    The benchmark fingerprint is recomputed from the deterministic test split.
    The existing promotion pipeline evaluates the baseline and isolated candidate
    against that same test loader. No registry or live-model activation is called.
    """
    if not isinstance(active_model, NativeCognitiveCore):
        raise TypeError("active_model must be a NativeCognitiveCore")
    if not isinstance(corpus, CognitiveExperienceCorpus):
        raise TypeError("corpus must be a CognitiveExperienceCorpus")
    if not isinstance(ontology, ActionOntology) or ontology.size != active_model.num_actions:
        raise ValueError("ontology must match the active model action space")
    if not isinstance(current_config, ControlledLearningConfig):
        raise TypeError("current_config must be a ControlledLearningConfig")
    if not isinstance(promotion_policy, PromotionPolicy):
        raise TypeError("promotion_policy must be a PromotionPolicy")

    current_parameters = dataclasses.asdict(current_config)
    expected_benchmark = examples_fingerprint(
        corpus.split(seed=current_config.split_seed)["test"]
    )
    if not approved:
        return execute_controlled_experiment(
            context=context, model_id=model_id, cycle_id=cycle_id,
            current_parameters=current_parameters, proposal=proposal,
            benchmark_sha256=expected_benchmark, causal_memory=causal_memory,
            approved=False,
            run_isolated_candidate=lambda _parameters, _benchmark: None,
        )

    if proposal.proposed_parameters is None:
        raise ValueError("proposal does not contain candidate parameters")
    proposed = dict(proposal.proposed_parameters)
    if set(proposed) != set(current_parameters):
        raise ValueError("proposal configuration fields do not match ControlledLearningConfig")
    training_parameters = proposed.get("training")
    if not isinstance(training_parameters, Mapping):
        raise ValueError("proposal training configuration must be a mapping")
    proposed["training"] = CognitiveTrainingConfig(**dict(training_parameters))
    candidate_config = ControlledLearningConfig(**proposed)
    if candidate_config.split_seed != current_config.split_seed:
        raise ValueError("controlled experiments cannot change split_seed; benchmark identity must remain fixed")
    if dataclasses.asdict(candidate_config) != dict(proposal.proposed_parameters):
        raise ValueError("proposal parameters are not in canonical native config form")

    def run_candidate(parameters: Mapping[str, Any], benchmark_sha256: str) -> PromotionResult:
        if benchmark_sha256 != expected_benchmark:
            raise ValueError("requested benchmark does not match the corpus test split")
        if dict(parameters) != dict(proposal.proposed_parameters):
            raise ValueError("runner parameters differ from the approved proposal")
        learned = learn_and_promote(
            active_model, corpus, ontology=ontology, device=device,
            config=candidate_config, promotion_policy=promotion_policy,
        )
        return learned.promotion

    return execute_controlled_experiment(
        context=context, model_id=model_id, cycle_id=cycle_id,
        current_parameters=current_parameters, proposal=proposal,
        benchmark_sha256=expected_benchmark, causal_memory=causal_memory,
        approved=True, run_isolated_candidate=run_candidate,
    )
