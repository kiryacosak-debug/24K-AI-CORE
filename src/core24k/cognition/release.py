"""Orchestrate corpus learning, private checkpointing and guarded activation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core24k.auth.session import PrincipalContext
from core24k.registry.cognitive_checkpoints import (
    CognitiveCheckpointStore, save_promoted_cognitive_checkpoint,
)
from core24k.registry.versions import (
    CognitiveModelVersion, CognitiveModelVersionRepository, ModelActivation,
    _UNSET,
)
from core24k.training.controlled_learning import (
    ControlledLearningConfig, ControlledLearningResult,
)
from core24k.training.promotion import PromotionPolicy


@dataclass(frozen=True)
class CognitiveReleaseResult:
    learning: ControlledLearningResult
    registered_version: CognitiveModelVersion | None
    activation: ModelActivation | None


class CognitiveLearningRelease:
    """One explicit, auditable path from verified corpus to a loadable model release.

    Learning and promotion always run first. Rejected candidates never reach
    storage. Approved candidates are saved and registered privately. Activation
    is opt-in and uses compare-and-swap when an expected version is supplied.
    """

    def __init__(
        self, *, cycle: Any, checkpoint_store: CognitiveCheckpointStore,
        version_registry: CognitiveModelVersionRepository,
    ) -> None:
        self._cycle = cycle
        self._checkpoint_store = checkpoint_store
        self._registry = version_registry

    def run(
        self, model: Any, corpus: Any, *, ontology: Any, device: Any,
        context: PrincipalContext, model_id: str, version: str,
        config: ControlledLearningConfig = ControlledLearningConfig(),
        promotion_policy: PromotionPolicy = PromotionPolicy(),
        activate: bool = False,
        expected_active_version: str | None | object = _UNSET,
        activation_reason: str = "controlled cognitive candidate passed promotion gates",
    ) -> CognitiveReleaseResult:
        if activate and expected_active_version is _UNSET:
            raise ValueError(
                "activation requires expected_active_version for compare-and-swap safety"
            )
        learning = self._cycle.learn_from_corpus(
            model, corpus, ontology=ontology, device=device,
            config=config, promotion_policy=promotion_policy,
        )
        if not learning.promotion.promoted:
            return CognitiveReleaseResult(learning, None, None)

        record = save_promoted_cognitive_checkpoint(
            model_id=model_id, version=version, promotion=learning.promotion,
            store=self._checkpoint_store, registry=self._registry, context=context,
        )
        activation = None
        if activate:
            activation = self._registry.activate(
                model_id, version, reason=activation_reason, context=context,
                expected_active_version=expected_active_version,
            )
        return CognitiveReleaseResult(learning, record, activation)
