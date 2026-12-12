"""Train a candidate from the authenticated durable experience corpus.

This workflow never activates a candidate. Only a promotion-approved model is
checkpointed and registered; activation remains an explicit separate operation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from core24k.auth.session import PrincipalContext
from core24k.data.persistent_experiences import SQLiteCognitiveExperienceStore
from core24k.data.cognitive_experiences import ActionOntology
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.registry.cognitive_checkpoints import (
    CognitiveCheckpointStore, save_promoted_cognitive_checkpoint,
)
from core24k.registry.versions import CognitiveModelVersion, CognitiveModelVersionRepository
from core24k.training.controlled_learning import (
    ControlledLearningConfig, ControlledLearningResult, learn_and_promote,
)
from core24k.training.promotion import PromotionPolicy


@dataclass(frozen=True)
class PersistentLearningCycleResult:
    experience_count: int
    split_counts: dict[str, int]
    training: ControlledLearningResult
    registered_version: CognitiveModelVersion | None


def train_from_persistent_experiences(
    *,
    store: SQLiteCognitiveExperienceStore,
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
) -> PersistentLearningCycleResult:
    """Load tenant-owned verified experiences, train/evaluate, and register promotion.

    An unsuccessful or inconclusive candidate leaves the active model and version
    registry untouched. This function intentionally does not activate a version.
    """
    if not isinstance(store, SQLiteCognitiveExperienceStore):
        raise TypeError("store must be a SQLiteCognitiveExperienceStore")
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

    training = learn_and_promote(
        active_model, corpus, ontology=ontology, device=device,
        config=config, promotion_policy=promotion_policy,
    )
    registered = None
    if training.promotion.promoted:
        registered = save_promoted_cognitive_checkpoint(
            model_id=model_id, version=candidate_version,
            promotion=training.promotion, store=checkpoint_store,
            registry=version_registry, context=context,
        )
    return PersistentLearningCycleResult(
        experience_count=count, split_counts=split_counts,
        training=training, registered_version=registered,
    )
