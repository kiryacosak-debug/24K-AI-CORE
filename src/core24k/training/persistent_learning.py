"""Train a candidate from the authenticated durable experience corpus.

Newly admitted experiences can be trained incrementally with bounded replay.
Every attempt can be appended to the tenant-scoped learning-cycle ledger.
Candidates are never activated automatically.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping

import torch

from core24k.auth.session import PrincipalContext
from core24k.data.persistent_experiences import CognitiveExperienceStore
from core24k.data.persistent_visual_features import SQLiteVisualFeatureStore
from core24k.data.cognitive_experiences import ActionOntology, CognitiveExperienceCorpus
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.registry.cognitive_checkpoints import (
    CognitiveCheckpointStore, save_promoted_cognitive_checkpoint,
)
from core24k.registry.versions import CognitiveModelVersion, CognitiveModelVersionRepository
from core24k.training.controlled_learning import (
    ControlledLearningConfig, ControlledLearningResult, learn_and_promote,
)
from core24k.training.learning_history import (
    LearningCycleLedger, LearningCycleRecord, LearningHistoryAnalysis,
    LearningDecisionGuidance, analyze_learning_history, examples_fingerprint,
    make_learning_cycle_record, recommend_learning_action,
)
from core24k.training.promotion import PromotionPolicy


@dataclass(frozen=True)
class PersistentLearningCycleResult:
    experience_count: int
    split_counts: dict[str, int]
    training: ControlledLearningResult
    registered_version: CognitiveModelVersion | None
    cycle_record: LearningCycleRecord | None = None
    history_analysis: LearningHistoryAnalysis | None = None
    decision_guidance: LearningDecisionGuidance | None = None


@dataclass(frozen=True)
class VerifiedFeedbackTrainingResult:
    """Admission receipt plus optional candidate-training result."""
    persisted_example_ids: tuple[str, ...]
    train_example_ids: tuple[str, ...]
    held_out_example_ids: tuple[str, ...]
    training_result: Any | None
    deferred_reason: str | None = None

    @property
    def ready(self) -> bool:
        return self.training_result is not None and self.deferred_reason is None


def _component_aware_replay_priorities(
    difficulty: Mapping[str, float],
    components: Mapping[str, Mapping[str, float]],
    *,
    task_emphasis: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Blend overall difficulty with robustly normalized task-specific errors.

    Component errors are normalized by their cross-example median so language,
    action, value and video losses do not compete merely because their units
    differ. The result is bounded and is consumed only by train-split replay.
    """
    if not isinstance(difficulty, Mapping) or not isinstance(components, Mapping):
        raise TypeError("difficulty and components must be mappings")
    emphasis = dict(task_emphasis or {})
    allowed = {"language", "action", "value", "video_transition", "action_outcome_value", "action_outcome_policy", "action_outcome_advantage", "action_outcome_baseline", "action_outcome_uncertainty", "action_utility_alignment", "action_confidence_calibration"}
    if any(key not in allowed for key in emphasis):
        raise ValueError("unknown replay task emphasis")
    clean: dict[str, dict[str, float]] = {}
    for example_id, values in components.items():
        if not isinstance(example_id, str) or not example_id or not isinstance(values, Mapping):
            continue
        row = {}
        for task, raw in values.items():
            if task in allowed and isinstance(raw, (int, float)) and not isinstance(raw, bool):
                value = float(raw)
                if torch.isfinite(torch.tensor(value)) and value >= 0:
                    row[task] = value
        if row:
            clean[example_id] = row
    medians: dict[str, float] = {}
    for task in allowed:
        values = sorted(row[task] for row in clean.values() if task in row and row[task] > 0)
        if values:
            middle = len(values) // 2
            medians[task] = values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2
    result = {}
    for example_id, raw_base in difficulty.items():
        if not isinstance(example_id, str) or not isinstance(raw_base, (int, float)) or isinstance(raw_base, bool):
            continue
        base = float(raw_base)
        if not torch.isfinite(torch.tensor(base)) or base <= 0:
            continue
        row = clean.get(example_id, {})
        task_scores = []
        for task, value in row.items():
            scale = medians.get(task, 0.0)
            if scale <= 1e-12:
                continue
            weight = float(emphasis.get(task, 1.0))
            if not torch.isfinite(torch.tensor(weight)) or weight <= 0:
                raise ValueError("task emphasis must be finite and positive")
            task_scores.append((min(4.0, max(0.25, value / scale)), min(2.0, max(0.5, weight))))
        if task_scores:
            total_weight = sum(weight for _, weight in task_scores)
            targeted = sum(score * weight for score, weight in task_scores) / total_weight
            base = 0.5 * min(4.0, max(0.25, base)) + 0.5 * targeted
        result[example_id] = min(4.0, max(0.25, base))
    return result


def train_from_persistent_experiences(
    *,
    store: CognitiveExperienceStore,
    context: PrincipalContext,
    active_model: NativeCognitiveCore,
    ontology: ActionOntology,
    device: torch.device,
    model_id: str,
    candidate_version: str,
    checkpoint_store: CognitiveCheckpointStore,
    version_registry: CognitiveModelVersionRepository,
    config: ControlledLearningConfig = ControlledLearningConfig(),
    promotion_policy: PromotionPolicy = PromotionPolicy(),
    training_example_ids: frozenset[str] | None = None,
    cycle_ledger: LearningCycleLedger | None = None,
    visual_store: SQLiteVisualFeatureStore | None = None,
    visual_input_dims: Mapping[str, int] | None = None,
) -> PersistentLearningCycleResult:
    """Train from a tenant snapshot, optionally replaying prior train examples.

    If training_example_ids is supplied, only those newly admitted train-split
    examples plus the configured deterministic replay sample are optimized.
    Validation and test partitions remain isolated. A promoted candidate is
    checkpointed and registered, but never activated by this operation.
    When cycle_ledger is supplied, both accepted and rejected attempts are
    recorded with corpus, benchmark, model-state and evaluation fingerprints.
    """
    if not isinstance(store, CognitiveExperienceStore):
        raise TypeError("store must implement CognitiveExperienceStore")
    if not isinstance(context, PrincipalContext):
        raise TypeError("authenticated PrincipalContext is required")
    if not isinstance(active_model, NativeCognitiveCore):
        raise TypeError("active_model must be a NativeCognitiveCore")
    if not isinstance(ontology, ActionOntology):
        raise TypeError("ontology must be an ActionOntology")
    if not isinstance(device, torch.device):
        raise TypeError("device must be a torch.device")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be non-empty")
    if not isinstance(candidate_version, str) or not candidate_version.strip():
        raise ValueError("candidate_version must be non-empty")
    if training_example_ids is not None and (
        not isinstance(training_example_ids, frozenset)
        or not training_example_ids
        or any(not isinstance(value, str) or not value for value in training_example_ids)
    ):
        raise ValueError("training_example_ids must be a non-empty frozenset of IDs")
    if cycle_ledger is not None and (
        not callable(getattr(cycle_ledger, "append", None))
        or not callable(getattr(cycle_ledger, "list", None))
    ):
        raise TypeError("cycle_ledger must provide append(record, context=...) and list(context=..., model_id=...)")

    count = store.count(context=context)
    corpus = store.load(context=context)
    if count != len(corpus.examples()):
        raise RuntimeError("durable corpus count changed during snapshot loading")
    groups = {item.group_id for item in corpus.examples()}
    if len(groups) < 3:
        raise ValueError("at least three independent verified experience groups are required")
    splits = corpus.split(seed=config.split_seed)
    split_counts = {name: len(rows) for name, rows in splits.items()}
    if any(value == 0 for value in split_counts.values()):
        raise ValueError(
            "deterministic train/validation/test split is empty; collect more "
            f"independent experience groups (split counts: {split_counts})"
        )

    if (visual_store is None) != (visual_input_dims is None):
        raise ValueError("visual_store and visual_input_dims must be supplied together")
    visual_records = None
    if visual_store is not None:
        if not isinstance(visual_store, SQLiteVisualFeatureStore):
            raise TypeError("visual_store must be a SQLiteVisualFeatureStore")
        visual_records = visual_store.load(context=context)

    replay_action_priority = None
    replay_example_priority = None
    matching_history = []
    if cycle_ledger is not None:
        prior_records = cycle_ledger.list(context=context, model_id=model_id)
        benchmark = examples_fingerprint(splits["test"])
        matching_history = [record for record in prior_records if record.benchmark_sha256 == benchmark]
        if matching_history:
            latest_metrics = matching_history[-1].candidate_metrics
            per_action = latest_metrics.get("per_action_accuracy", []) if isinstance(latest_metrics, Mapping) else []
            replay_action_priority = {
                str(row["action"]): max(0.25, min(4.0, 1.0 - float(row["accuracy"]) + 0.25))
                for row in per_action
                if isinstance(row, Mapping) and isinstance(row.get("action"), str)
                and isinstance(row.get("accuracy"), (int, float))
                and 0.0 <= float(row["accuracy"]) <= 1.0
            }
            raw_difficulty = latest_metrics.get("per_example_difficulty", {}) if isinstance(latest_metrics, Mapping) else {}
            raw_components = latest_metrics.get("per_example_error_components", {}) if isinstance(latest_metrics, Mapping) else {}
            if isinstance(raw_difficulty, Mapping):
                replay_example_priority = {
                    str(example_id): float(score)
                    for example_id, score in raw_difficulty.items()
                    if isinstance(example_id, str) and isinstance(score, (int, float))
                    and not isinstance(score, bool) and torch.isfinite(torch.tensor(float(score)))
                    and float(score) > 0
                }
        component_history: list[dict[str, float]] = []
        for record in matching_history:
            metrics = record.candidate_metrics
            per_example = metrics.get("per_example_error_components", {}) if isinstance(metrics, Mapping) else {}
            means: dict[str, float] = {}
            if isinstance(per_example, Mapping):
                for task in ("language", "action", "value", "video_transition", "action_outcome_value", "action_outcome_policy", "action_outcome_advantage", "action_outcome_baseline", "action_outcome_uncertainty", "action_utility_alignment", "action_confidence_calibration"):
                    values = [
                        float(row[task]) for row in per_example.values()
                        if isinstance(row, Mapping)
                        and isinstance(row.get(task), (int, float))
                        and not isinstance(row.get(task), bool)
                        and torch.isfinite(torch.tensor(float(row[task])))
                        and float(row[task]) >= 0
                    ]
                    if values:
                        means[task] = sum(values) / len(values)
            if not means and isinstance(metrics, Mapping):
                legacy = metrics.get("training_next_state_loss")
                if isinstance(legacy, (int, float)) and not isinstance(legacy, bool) and legacy >= 0:
                    means["video_transition"] = float(legacy)
            component_history.append(means)
        if isinstance(raw_difficulty, Mapping) and isinstance(raw_components, Mapping):
            emphasis = {}
            if len(component_history) >= 2:
                previous_errors, latest_errors = component_history[-2], component_history[-1]
                for task in ("language", "action", "value", "video_transition", "action_outcome_value", "action_outcome_policy", "action_outcome_advantage", "action_outcome_baseline", "action_outcome_uncertainty", "action_utility_alignment", "action_confidence_calibration"):
                    before, after = previous_errors.get(task), latest_errors.get(task)
                    if before is not None and after is not None and before > 1e-8:
                        if after > before * 1.02:
                            emphasis[task] = 1.25
                        elif after < before * 0.98:
                            emphasis[task] = 0.8
            replay_example_priority = _component_aware_replay_priorities(
                replay_example_priority or raw_difficulty, raw_components,
                task_emphasis=emphasis,
            )
        if len(component_history) >= 2:
            previous, latest = component_history[-2], component_history[-1]
            weights = {
                "language": config.training.language_weight,
                "action": config.training.action_weight,
                "value": config.training.value_weight,
                "video_transition": config.training.next_state_prediction_weight,
                "action_outcome_value": config.training.action_outcome_value_weight,
                "action_outcome_policy": config.training.action_outcome_policy_weight,
                "action_outcome_baseline": config.training.action_outcome_baseline_weight,
                "action_outcome_uncertainty": config.training.action_outcome_uncertainty_weight,
                "action_utility_alignment": config.training.action_utility_alignment_weight,
                "action_confidence_calibration": config.training.action_confidence_calibration_weight,
            }
            adjusted = {}
            for task, weight in weights.items():
                if weight <= 0 or task not in previous or task not in latest:
                    adjusted[task] = weight
                    continue
                before, after = previous[task], latest[task]
                if before > 1e-8 and after > before * 1.02:
                    adjusted[task] = min(2.0, weight * 1.10)
                elif before > 1e-8 and after < before * 0.98:
                    adjusted[task] = max(0.1, weight * 0.95)
                else:
                    adjusted[task] = weight
            config = replace(config, training=replace(
                config.training,
                language_weight=adjusted["language"],
                action_weight=adjusted["action"],
                value_weight=adjusted["value"],
                next_state_prediction_weight=adjusted["video_transition"],
                action_outcome_value_weight=adjusted["action_outcome_value"],
                action_outcome_policy_weight=adjusted["action_outcome_policy"],
                action_outcome_baseline_weight=adjusted["action_outcome_baseline"],
                action_outcome_uncertainty_weight=adjusted["action_outcome_uncertainty"],
                action_utility_alignment_weight=adjusted["action_utility_alignment"],
                action_confidence_calibration_weight=adjusted["action_confidence_calibration"],
            ))

    training = learn_and_promote(
        active_model, corpus, ontology=ontology, device=device,
        config=config, promotion_policy=promotion_policy,
        training_example_ids=training_example_ids,
        replay_action_priority=replay_action_priority,
        replay_example_priority=replay_example_priority,
        visual_records=visual_records, visual_input_dims=visual_input_dims,
    )
    if cycle_ledger is not None and matching_history:
        accumulated_difficulty: dict[str, float] = {}
        for record in matching_history:
            metrics = record.candidate_metrics
            stored = metrics.get("per_example_difficulty", {}) if isinstance(metrics, Mapping) else {}
            if isinstance(stored, Mapping):
                for example_id, score in stored.items():
                    if (isinstance(example_id, str) and isinstance(score, (int, float))
                            and not isinstance(score, bool)
                            and torch.isfinite(torch.tensor(float(score))) and float(score) > 0):
                        accumulated_difficulty[example_id] = float(score)
        accumulated_difficulty.update(training.per_example_difficulty or {})
        bounded_difficulty = dict(sorted(
            accumulated_difficulty.items(), key=lambda item: (-item[1], item[0]),
        )[:512])
        bounded_ids = set(bounded_difficulty)
        accumulated_components: dict[str, Mapping[str, float]] = {}
        for record in matching_history:
            metrics = record.candidate_metrics
            stored = metrics.get("per_example_error_components", {}) if isinstance(metrics, Mapping) else {}
            if isinstance(stored, Mapping):
                for example_id, values in stored.items():
                    if isinstance(example_id, str) and isinstance(values, Mapping):
                        clean = {str(name): float(value) for name, value in values.items()
                                 if isinstance(name, str) and isinstance(value, (int, float))
                                 and not isinstance(value, bool) and torch.isfinite(torch.tensor(float(value)))
                                 and float(value) >= 0}
                        if clean:
                            accumulated_components[example_id] = clean
        accumulated_components.update(training.per_example_error_components or {})
        training = replace(
            training, per_example_difficulty=bounded_difficulty,
            per_example_error_components={key: accumulated_components[key] for key in bounded_ids
                                          if key in accumulated_components},
        )

    registered = None
    if training.promotion.promoted:
        registered = save_promoted_cognitive_checkpoint(
            model_id=model_id, version=candidate_version,
            promotion=training.promotion, store=checkpoint_store,
            registry=version_registry, context=context,
        )

    cycle_record = None
    if cycle_ledger is not None:
        cycle_record = make_learning_cycle_record(
            context=context, model_id=model_id,
            candidate_version=candidate_version, corpus=corpus,
            learning=training,
            registered_artifact_ref=(
                registered.artifact_ref if registered is not None else None
            ),
            benchmark_sha256=examples_fingerprint(splits["test"]),
        )
        cycle_ledger.append(cycle_record, context=context)
        model_history = cycle_ledger.list(context=context, model_id=model_id)
        history_analysis = analyze_learning_history(
            model_history, benchmark_sha256=cycle_record.benchmark_sha256,
        )
        decision_guidance = recommend_learning_action(
            model_history, benchmark_sha256=cycle_record.benchmark_sha256,
        )

    else:
        history_analysis = None
        decision_guidance = None

    return PersistentLearningCycleResult(
        experience_count=count, split_counts=split_counts,
        training=training, registered_version=registered,
        cycle_record=cycle_record, history_analysis=history_analysis,
        decision_guidance=decision_guidance,
    )


def train_from_verified_feedback(*, ledger, feedback_records, **training_arguments):
    """Persist verified feedback; train when the corpus has valid held-out splits.

    Small batches are retained durably while evidence accumulates. Once the
    combined tenant corpus has independent groups and non-empty train,
    validation, and test partitions, only newly admitted train-split examples
    enter incremental optimization. Held-out feedback remains evaluation-only.
    Candidate promotion/registration follows the guarded pipeline and never
    activates the model automatically.
    """
    from core24k.learning.feedback import persist_verified_feedback_examples

    if "training_example_ids" in training_arguments:
        raise ValueError("training_example_ids are derived from the verified feedback batch")
    store = training_arguments.get("store")
    context = training_arguments.get("context")
    config = training_arguments.get("config", ControlledLearningConfig())
    if not isinstance(store, CognitiveExperienceStore):
        raise TypeError("store must implement CognitiveExperienceStore")
    if not isinstance(context, PrincipalContext):
        raise TypeError("authenticated PrincipalContext is required")
    if not isinstance(config, ControlledLearningConfig):
        raise TypeError("config must be ControlledLearningConfig")
    active_model = training_arguments.get("active_model")
    ontology = training_arguments.get("ontology")
    device = training_arguments.get("device")
    model_id = training_arguments.get("model_id")
    candidate_version = training_arguments.get("candidate_version")
    if not isinstance(active_model, NativeCognitiveCore):
        raise TypeError("active_model must be a NativeCognitiveCore")
    if not isinstance(ontology, ActionOntology):
        raise TypeError("ontology must be an ActionOntology")
    if not isinstance(device, torch.device):
        raise TypeError("device must be a torch.device")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be non-empty")
    if not isinstance(candidate_version, str) or not candidate_version.strip():
        raise ValueError("candidate_version must be non-empty")

    # Validate the full prospective corpus before committing any new labels.
    existing = store.load(context=context)
    # Build incoming examples without writing, then validate the exact split.
    from core24k.learning.feedback import FeedbackTrainingSpec
    from core24k.data.cognitive_experiences import CognitiveExperienceCorpus
    specs = tuple(feedback_records)
    if not specs:
        raise ValueError("at least one feedback training record is required")
    if any(not isinstance(item, FeedbackTrainingSpec) for item in specs):
        raise TypeError("every feedback record must be a FeedbackTrainingSpec")
    prospective = CognitiveExperienceCorpus()
    for example in existing.examples():
        prospective.add(example)
    # A temporary in-memory append validates all labels and duplicate constraints.
    from core24k.learning.feedback import LearningLedger
    if not isinstance(ledger, LearningLedger):
        raise TypeError("ledger must be a LearningLedger")
    new_examples = []
    seen_predictions = set()
    seen_ids = set()
    for item in specs:
        if item.prediction_id in seen_predictions or item.example_id in seen_ids:
            raise ValueError("feedback batch contains duplicate prediction or example IDs")
        seen_predictions.add(item.prediction_id)
        seen_ids.add(item.example_id)
        if item.rights_verified is not True or not isinstance(item.license_id, str) or not item.license_id.strip():
            raise PermissionError("training feedback requires verified rights and a non-empty license")
        if not isinstance(item.experience_text, str) or not item.experience_text.strip():
            raise ValueError("experience_text must be non-empty")
        assessment = ledger.assess(item.prediction_id)
        if assessment.prediction.strategy_id not in ontology.action_ids:
            raise ValueError(
                f"feedback strategy {assessment.prediction.strategy_id!r} is absent from the action ontology"
            )
        outcome = assessment.outcome
        if outcome is None or not outcome.verified:
            raise PermissionError("only verified feedback can enter the training corpus")
        if outcome.observed_value is None:
            raise ValueError("verified feedback requires an explicit numeric observed_value")
        from core24k.data.cognitive_experiences import CognitiveTrainingExample
        example = CognitiveTrainingExample(
            example_id=item.example_id, group_id=item.group_id,
            text=item.experience_text, action_id=assessment.prediction.strategy_id,
            value_target=outcome.observed_value, source=outcome.source,
            license_id=item.license_id, rights_verified=True,
            observed_action_outcome_value=outcome.observed_value,
        )
        prospective.add(example)
        new_examples.append(example)

    groups = {item.group_id for item in prospective.examples()}
    splits = prospective.split(seed=config.split_seed)
    train_ids = {item.example_id for item in splits["train"]}
    new_train_ids = frozenset(item.example_id for item in new_examples if item.example_id in train_ids)
    new_held_out_ids = tuple(sorted(
        item.example_id for item in new_examples if item.example_id not in train_ids
    ))
    deferred_reason = None
    if len(groups) < 3:
        deferred_reason = f"collecting_independent_groups:{len(groups)}/3"
    elif any(not splits[name] for name in ("train", "validation", "test")):
        deferred_reason = "collecting_examples_for_non_empty_train_validation_test_splits"
    elif not new_train_ids:
        deferred_reason = "this_batch_has_no_new_train_split_examples"

    # append_corpus is transactional for both SQLite and PostgreSQL stores.
    # Admission is not discarded merely because the corpus is still growing.
    persist_verified_feedback_examples(ledger, store, context, specs)
    if deferred_reason is not None:
        return VerifiedFeedbackTrainingResult(
            persisted_example_ids=tuple(item.example_id for item in new_examples),
            train_example_ids=tuple(sorted(new_train_ids)),
            held_out_example_ids=new_held_out_ids,
            training_result=None, deferred_reason=deferred_reason,
        )
    training_arguments["training_example_ids"] = new_train_ids
    training_result = train_from_persistent_experiences(**training_arguments)
    return VerifiedFeedbackTrainingResult(
        persisted_example_ids=tuple(item.example_id for item in new_examples),
        train_example_ids=tuple(sorted(new_train_ids)),
        held_out_example_ids=new_held_out_ids,
        training_result=training_result,
    )
