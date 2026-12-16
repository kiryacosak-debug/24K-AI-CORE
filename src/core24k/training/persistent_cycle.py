"""Durable experience corpus -> isolated candidate -> verified checkpoint registry.

This orchestration never activates a newly registered version automatically.
Activation remains a separate compare-and-swap operation after review.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from typing import Any

import torch

from core24k.auth.session import PrincipalContext
from core24k.data.cognitive_experiences import ActionOntology
from core24k.data.persistent_experiences import CognitiveExperienceStore
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.registry.cognitive_checkpoints import (
    CognitiveCheckpointStore, save_promoted_cognitive_checkpoint,
)
from core24k.registry.versions import (
    CognitiveModelVersion, CognitiveModelVersionRepository,
)
from .controlled_learning import (
    ControlledLearningConfig, ControlledLearningResult, learn_and_promote,
)
from .promotion import PromotionPolicy
from .learning_history import (
    LearningCycleLedger, LearningCycleRecord, corpus_fingerprint, examples_fingerprint,
    make_learning_cycle_record,
)
from .longitudinal import LongitudinalComparison, compare_benchmark_metrics
from .regression_diagnostics import (
    RegressionDiagnosis, RegressionDiagnosticInput, diagnose_regression,
)
from .causal_memory import (
    CausalLearningMemory, InterventionPrecedent, intervention_fingerprint,
    make_intervention_record, summarize_precedents, propose_controlled_experiment,
    ControlledExperimentProposal,
)


@dataclass(frozen=True)
class PersistentLearningCycleResult:
    corpus_examples: int
    learning: ControlledLearningResult | None
    registered_version: CognitiveModelVersion | None
    cycle_record: LearningCycleRecord | None
    skipped_unchanged_dataset: bool = False
    incremental_new_examples: int = 0
    replay_examples: int = 0
    longitudinal_comparison: LongitudinalComparison | None = None
    regression_diagnosis: RegressionDiagnosis | None = None
    prior_intervention_precedent: InterventionPrecedent | None = None
    next_experiment_proposal: ControlledExperimentProposal | None = None


def run_persistent_learning_cycle(
    active_model: NativeCognitiveCore,
    experience_store: CognitiveExperienceStore,
    *,
    context: PrincipalContext,
    ontology: ActionOntology,
    device: torch.device,
    model_id: str,
    version: str,
    checkpoint_store: CognitiveCheckpointStore,
    version_registry: CognitiveModelVersionRepository,
    cycle_ledger: LearningCycleLedger,
    config: ControlledLearningConfig = ControlledLearningConfig(),
    promotion_policy: PromotionPolicy = PromotionPolicy(),
    causal_memory: CausalLearningMemory | None = None,
) -> PersistentLearningCycleResult:
    """Train only from ready tenant experiences and register only gated candidates.

    The store's load() contract excludes staged/incomplete ingestion records.
    Training uses grouped train/validation/test splits; the test split remains
    isolated inside learn_and_promote. Failed candidates are never checkpointed.
    Successful candidates are persisted and registered, but not activated.
    """
    if not isinstance(active_model, NativeCognitiveCore):
        raise TypeError("active_model must be a NativeCognitiveCore")
    if not isinstance(experience_store, CognitiveExperienceStore):
        raise TypeError("experience_store must implement CognitiveExperienceStore")
    if not isinstance(context, PrincipalContext):
        raise TypeError("authenticated PrincipalContext is required")
    if not isinstance(ontology, ActionOntology) or ontology.size != active_model.num_actions:
        raise ValueError("ontology must match the native model action space")
    if not callable(getattr(cycle_ledger, "append", None)) or not callable(getattr(cycle_ledger, "list", None)):
        raise TypeError("cycle_ledger must expose append(record, context=...) and list(context=...)")
    if causal_memory is not None and (
        not callable(getattr(causal_memory, "append", None))
        or not callable(getattr(causal_memory, "similar", None))
    ):
        raise TypeError("causal_memory must expose append(record, context=...) and similar(...)")

    corpus = experience_store.load(context=context)
    corpus_examples = len(corpus.examples())
    if corpus_examples == 0:
        raise ValueError("no ready, rights-verified experiences are available for training")

    dataset_sha256 = corpus_fingerprint(corpus)
    split = corpus.split(seed=config.split_seed)
    benchmark_sha256 = examples_fingerprint(split["test"])
    history = cycle_ledger.list(context=context, model_id=model_id)
    intervention_parameters = asdict(config)
    intervention_sha256 = intervention_fingerprint(intervention_parameters)
    prior_intervention_precedent = None
    next_experiment_proposal = None
    if causal_memory is not None:
        prior_records = causal_memory.similar(
            context=context, model_id=model_id, benchmark_sha256=benchmark_sha256,
            intervention_sha256=intervention_sha256,
        )
        prior_intervention_precedent = summarize_precedents(prior_records)
        benchmark_records = causal_memory.for_benchmark(
            context=context, model_id=model_id, benchmark_sha256=benchmark_sha256,
        )
        next_experiment_proposal = propose_controlled_experiment(
            intervention_parameters, benchmark_records,
        )
    if history and history[-1].dataset_sha256 == dataset_sha256:
        return PersistentLearningCycleResult(
            corpus_examples=corpus_examples,
            learning=None,
            registered_version=None,
            cycle_record=history[-1],
            skipped_unchanged_dataset=True,
        )

    training_example_ids = None
    incremental_new_examples = 0
    replay_examples = 0
    new_examples_by_action = None
    replay_examples_by_action = None
    if history and history[-1].example_ids:
        previous_ids = set(history[-1].example_ids)
        current_ids = {item.example_id for item in corpus.examples()}
        new_ids = current_ids - previous_ids
        train_ids = {item.example_id for item in split["train"]}
        new_train_ids = new_ids & train_ids
        if not new_train_ids:
            raise ValueError(
                "new experiences contain no examples in the deterministic training split; "
                "add more independent experience groups before training"
            )
        old_train_ids = train_ids & previous_ids
        replay_ids = frozenset(sorted(
            old_train_ids,
            key=lambda item: hashlib.sha256(f"24k-replay-v1:{item}".encode("utf-8")).hexdigest(),
        )[:config.replay_examples])
        training_example_ids = frozenset(new_train_ids | set(replay_ids))
        incremental_new_examples = len(new_train_ids)
        replay_examples = len(replay_ids)
        by_id = {item.example_id: item for item in corpus.examples()}
        new_examples_by_action = {}
        replay_examples_by_action = {}
        for example_id in new_train_ids:
            action = by_id[example_id].action_id
            new_examples_by_action[action] = new_examples_by_action.get(action, 0) + 1
        for example_id in replay_ids:
            action = by_id[example_id].action_id
            replay_examples_by_action[action] = replay_examples_by_action.get(action, 0) + 1

    learning = learn_and_promote(
        active_model, corpus, ontology=ontology, device=device,
        config=config, promotion_policy=promotion_policy,
        training_example_ids=training_example_ids,
    )
    registered = None
    if learning.promotion.promoted:
        registered = save_promoted_cognitive_checkpoint(
            model_id=model_id, version=version, promotion=learning.promotion,
            store=checkpoint_store, registry=version_registry, context=context,
        )
    record = make_learning_cycle_record(
        context=context, model_id=model_id, candidate_version=version,
        corpus=corpus, learning=learning,
        registered_artifact_ref=registered.artifact_ref if registered is not None else None,
        benchmark_sha256=benchmark_sha256,
    )
    cycle_ledger.append(record, context=context)
    previous_accepted = next(
        (item for item in reversed(history) if item.status == "candidate_registered"),
        None,
    )
    comparison = None
    diagnosis = None
    if previous_accepted is not None:
        comparison = compare_benchmark_metrics(
            previous_accepted.candidate_metrics, record.candidate_metrics,
            previous_benchmark_sha256=previous_accepted.benchmark_sha256,
            current_benchmark_sha256=record.benchmark_sha256,
        )
        if comparison.comparable and comparison.status == "regression":
            previous_actions = {
                row["action"]: row["accuracy"]
                for row in previous_accepted.candidate_metrics.get("per_action_accuracy", ())
            }
            current_actions = {
                row["action"]: row["accuracy"]
                for row in record.candidate_metrics.get("per_action_accuracy", ())
            }
            if previous_actions and current_actions:
                loss_deltas = {}
                if len(learning.training_history) >= 2:
                    first_epoch = learning.training_history[0]
                    last_epoch = learning.training_history[-1]
                    required = ("train_loss", "validation_loss")
                    if all(key in first_epoch and key in last_epoch for key in required):
                        loss_deltas = {
                            "training_loss_delta": float(last_epoch["train_loss"] - first_epoch["train_loss"]),
                            "validation_loss_delta": float(last_epoch["validation_loss"] - first_epoch["validation_loss"]),
                        }
                diagnosis = diagnose_regression(RegressionDiagnosticInput(
                    previous_action_accuracy=previous_actions,
                    current_action_accuracy=current_actions,
                    new_examples_by_action=new_examples_by_action,
                    replay_examples_by_action=replay_examples_by_action,
                    **loss_deltas,
                ))
    if causal_memory is not None:
        outcome = (
            "uncompared" if comparison is None else
            comparison.status if comparison.comparable else "incomparable"
        )
        causal_memory.append(make_intervention_record(
            context=context, model_id=model_id, cycle_id=record.cycle_id,
            benchmark_sha256=benchmark_sha256,
            intervention_parameters=intervention_parameters,
            baseline_sha256=learning.promotion.baseline_sha256,
            candidate_sha256=learning.promotion.candidate_sha256,
            outcome=outcome,
            action_accuracy_delta=(comparison.action_accuracy_delta if comparison and comparison.comparable else None),
            value_mae_delta=(comparison.value_mae_delta if comparison and comparison.comparable else None),
            value_rmse_delta=(comparison.value_rmse_delta if comparison and comparison.comparable else None),
            action_deltas=(dict(comparison.per_action_accuracy_deltas) if comparison and comparison.comparable else {}),
            new_examples=incremental_new_examples, replay_examples=replay_examples,
        ), context=context)
    return PersistentLearningCycleResult(
        corpus_examples=corpus_examples,
        learning=learning,
        registered_version=registered,
        cycle_record=record,
        incremental_new_examples=incremental_new_examples,
        replay_examples=replay_examples,
        longitudinal_comparison=comparison,
        regression_diagnosis=diagnosis,
        prior_intervention_precedent=prior_intervention_precedent,
        next_experiment_proposal=next_experiment_proposal,
    )
