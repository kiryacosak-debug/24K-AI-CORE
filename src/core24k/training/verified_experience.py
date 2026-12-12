"""Verified plan outcomes become durable memories and supervised experiences."""
from __future__ import annotations

from datetime import datetime
from typing import Any
import torch
from torch import Tensor

from core24k.auth.session import PrincipalContext
from core24k.cognition.cycle import CognitiveCycle
from core24k.cognition.plan_feedback import PlanObservation
from core24k.data.cognitive_experiences import CognitiveExperienceCorpus, CognitiveTrainingExample
from core24k.data.persistent_experiences import SQLiteCognitiveExperienceStore
from core24k.learning.feedback import FeedbackStatus


def ingest_verified_plan_experience(
    cycle: CognitiveCycle, corpus: CognitiveExperienceCorpus, *,
    observation: PlanObservation, model: Any, durable_memory: Any,
    context: PrincipalContext, input_ids: Tensor, example: CognitiveTrainingExample,
    occurred_at: datetime, experience_store: SQLiteCognitiveExperienceStore | None = None,
    attention_mask: Tensor | None = None, visual_inputs: Any = None,
    salience: float = 0.8, confidence: float = 1.0, support_count: int = 1,
):
    """Persist a verified success or failure as a correctly labeled experience.

    Positive value target (1.0) requires both goal achievement and exact planned
    action execution. Verified failures/deviations are valid negative experiences
    (0.0), never mislabeled as successes. Unverified observations are rejected.
    """
    if not isinstance(cycle, CognitiveCycle):
        raise TypeError("cycle must be a CognitiveCycle")
    if not isinstance(corpus, CognitiveExperienceCorpus):
        raise TypeError("corpus must be a CognitiveExperienceCorpus")
    if not isinstance(observation, PlanObservation):
        raise TypeError("observation must be a PlanObservation")
    if not isinstance(example, CognitiveTrainingExample):
        raise TypeError("example must be a CognitiveTrainingExample")
    if not isinstance(context, PrincipalContext):
        raise TypeError("authenticated PrincipalContext is required")
    if experience_store is not None and not isinstance(experience_store, SQLiteCognitiveExperienceStore):
        raise TypeError("experience_store must be a SQLiteCognitiveExperienceStore")
    if not isinstance(input_ids, Tensor) or input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("input_ids must contain exactly one tokenized experience")
    if not isinstance(occurred_at, datetime) or occurred_at.tzinfo is None:
        raise ValueError("occurred_at must be timezone-aware")

    assessment = cycle.observer.validate_observation(observation)
    outcome = assessment.outcome
    if assessment.status not in (FeedbackStatus.MATCH, FeedbackStatus.MISMATCH) or outcome is None:
        raise PermissionError("only verified completed plan outcomes can be learned")
    if not outcome.verified or not outcome.provenance:
        raise PermissionError("verified outcome provenance is required")
    if observation.expected_actions != observation.observed_actions and observation.action_sequence_match:
        raise PermissionError("observation action-match flag is inconsistent")
    if observation.action_sequence_match != (observation.observed_actions == observation.expected_actions):
        raise PermissionError("observation action-match flag is inconsistent")
    if not observation.expected_actions:
        raise ValueError("plan experience must contain at least one planned action")
    if example.action_id != observation.expected_actions[0]:
        raise ValueError("training action label must match the plan's first action")
    if example.group_id != f"feedback:{observation.prediction_id}":
        raise ValueError("training group_id must bind to the observed plan")
    if example.source != outcome.source:
        raise ValueError("training source must match the verified outcome source")
    if not example.rights_verified or not example.license_id.strip():
        raise PermissionError("verified usage rights and license are required")

    positive = (
        assessment.status is FeedbackStatus.MATCH
        and observation.goal_achieved
        and observation.action_sequence_match
    )
    expected_target = 1.0 if positive else 0.0
    if example.value_target != expected_target:
        raise ValueError(
            f"verified outcome requires value_target={expected_target:.1f}; "
            "failed or deviated plans must not be labeled successful"
        )
    if any(item.example_id == example.example_id for item in corpus.examples()):
        raise ValueError("duplicate example_id")
    canonical = " ".join(example.text.split())
    if any(" ".join(item.text.split()) == canonical for item in corpus.examples()):
        raise ValueError("duplicate canonical training text")

    accept = getattr(durable_memory, "accept_experience", None)
    if not callable(accept):
        raise TypeError("durable_memory must expose accept_experience")
    memory_result = accept(
        model=model, context=context, entry_id=f"plan:{observation.prediction_id}",
        input_ids=input_ids, source=outcome.source, license_id=example.license_id,
        rights_verified=True, salience=salience, confidence=confidence,
        support_count=support_count, occurred_at=occurred_at,
        attention_mask=attention_mask, visual_inputs=visual_inputs,
    )
    action = getattr(getattr(memory_result, "action", None), "value",
                     getattr(memory_result, "action", None))
    if action == "deferred":
        raise PermissionError("verified experience did not pass durable-memory retention")
    if experience_store is not None:
        experience_store.append(example, context=context)
    cycle.ingest_verified_training_feedback(
        corpus, prediction_id=observation.prediction_id, example=example,
    )
    return memory_result
