"""Durable experience corpus -> isolated candidate -> verified checkpoint registry.

This orchestration never activates a newly registered version automatically.
Activation remains a separate compare-and-swap operation after review.
"""
from __future__ import annotations

from dataclasses import dataclass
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
    LearningCycleLedger, LearningCycleRecord, corpus_fingerprint, make_learning_cycle_record,
)


@dataclass(frozen=True)
class PersistentLearningCycleResult:
    corpus_examples: int
    learning: ControlledLearningResult | None
    registered_version: CognitiveModelVersion | None
    cycle_record: LearningCycleRecord | None
    skipped_unchanged_dataset: bool = False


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

    corpus = experience_store.load(context=context)
    corpus_examples = len(corpus.examples())
    if corpus_examples == 0:
        raise ValueError("no ready, rights-verified experiences are available for training")

    dataset_sha256 = corpus_fingerprint(corpus)
    history = cycle_ledger.list(context=context, model_id=model_id)
    if history and history[-1].dataset_sha256 == dataset_sha256:
        return PersistentLearningCycleResult(
            corpus_examples=corpus_examples,
            learning=None,
            registered_version=None,
            cycle_record=history[-1],
            skipped_unchanged_dataset=True,
        )

    learning = learn_and_promote(
        active_model, corpus, ontology=ontology, device=device,
        config=config, promotion_policy=promotion_policy,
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
    )
    cycle_ledger.append(record, context=context)
    return PersistentLearningCycleResult(
        corpus_examples=corpus_examples,
        learning=learning,
        registered_version=registered,
        cycle_record=record,
    )
