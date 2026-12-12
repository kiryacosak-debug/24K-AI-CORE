"""Staged cognitive-model training with held-out promotion gates.

The active model is never trained in place. A deep-copied candidate is trained
by a caller-supplied routine and promoted only after independent test evaluation.
"""
from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping

import torch
from torch import Tensor

from core24k.data.cognitive_experiences import ActionOntology
from core24k.models.cognitive_core import NativeCognitiveCore
from .evaluation import CognitiveEvaluationMetrics, evaluate_cognitive_capabilities


@dataclass(frozen=True)
class PromotionPolicy:
    max_action_accuracy_drop: float = 0.0
    max_value_mae_increase: float = 0.0
    min_action_accuracy_gain: float = 1e-6
    min_value_mae_improvement: float = 1e-6

    def __post_init__(self) -> None:
        values = (
            self.max_action_accuracy_drop, self.max_value_mae_increase,
            self.min_action_accuracy_gain, self.min_value_mae_improvement,
        )
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in values):
            raise TypeError("promotion thresholds must be numeric")
        if any(not torch.isfinite(torch.tensor(float(v))).item() or v < 0 for v in values):
            raise ValueError("promotion thresholds must be finite and non-negative")


@dataclass(frozen=True)
class PromotionResult:
    promoted: bool
    active_model: NativeCognitiveCore
    baseline: CognitiveEvaluationMetrics
    candidate: CognitiveEvaluationMetrics
    baseline_sha256: str
    candidate_sha256: str
    reasons: tuple[str, ...]


def state_dict_sha256(model: NativeCognitiveCore) -> str:
    """Stable digest over ordered tensor names, dtypes, shapes, and raw bytes."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(repr(tuple(value.shape)).encode("ascii"))
        # Flatten first so scalar parameters (zero-dimensional tensors) hash safely.
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def promotion_reasons(
    baseline: CognitiveEvaluationMetrics,
    candidate: CognitiveEvaluationMetrics,
    policy: PromotionPolicy = PromotionPolicy(),
) -> tuple[str, ...]:
    """Return all failed gates; an unchanged candidate is not an improvement."""
    failures: list[str] = []
    if candidate.examples != baseline.examples:
        failures.append("held-out example count changed")
    if candidate.action_accuracy < baseline.action_accuracy - policy.max_action_accuracy_drop:
        failures.append("action accuracy regressed beyond policy")
    if candidate.value_mae > baseline.value_mae + policy.max_value_mae_increase:
        failures.append("value MAE regressed beyond policy")
    improved_action = candidate.action_accuracy >= baseline.action_accuracy + policy.min_action_accuracy_gain
    improved_value = candidate.value_mae <= baseline.value_mae - policy.min_value_mae_improvement
    if not (improved_action or improved_value):
        failures.append("candidate did not demonstrate a measurable improvement")
    return tuple(failures)


def promote_cognitive_candidate(
    active_model: NativeCognitiveCore,
    *,
    train_candidate: Callable[[NativeCognitiveCore], None],
    test_batches_factory: Callable[[], Iterable[Mapping[str, Tensor]]],
    ontology: ActionOntology,
    device: torch.device,
    policy: PromotionPolicy = PromotionPolicy(),
) -> PromotionResult:
    """Train an isolated copy and return it only when the held-out gates pass.

    The test-batch factory is invoked twice and must return the exact same
    untouched test split. Training/validation data must remain inside
    train_candidate; the test split must never be passed to that callback.
    """
    if not isinstance(active_model, NativeCognitiveCore):
        raise TypeError("active_model must be a NativeCognitiveCore")
    if not callable(train_candidate) or not callable(test_batches_factory):
        raise TypeError("training and test-batch factories must be callable")
    if not isinstance(ontology, ActionOntology) or ontology.size != active_model.num_actions:
        raise ValueError("ontology must match the active model action space")

    baseline_hash = state_dict_sha256(active_model)
    baseline_metrics = evaluate_cognitive_capabilities(
        active_model, test_batches_factory(), ontology=ontology, device=device,
    )

    candidate_model = copy.deepcopy(active_model)
    train_candidate(candidate_model)
    candidate_hash = state_dict_sha256(candidate_model)
    for name, tensor in candidate_model.state_dict().items():
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"candidate contains non-finite parameters: {name}")

    candidate_metrics = evaluate_cognitive_capabilities(
        candidate_model, test_batches_factory(), ontology=ontology, device=device,
    )
    failures = promotion_reasons(baseline_metrics, candidate_metrics, policy)
    if state_dict_sha256(active_model) != baseline_hash:
        raise RuntimeError("active model was modified during candidate training")
    return PromotionResult(
        promoted=not failures,
        active_model=candidate_model if not failures else active_model,
        baseline=baseline_metrics,
        candidate=candidate_metrics,
        baseline_sha256=baseline_hash,
        candidate_sha256=candidate_hash,
        reasons=failures,
    )
