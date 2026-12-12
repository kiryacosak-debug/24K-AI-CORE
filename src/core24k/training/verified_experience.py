"""Verified plan outcomes become durable memories and supervised experiences.

This is an explicit ingestion boundary: it never executes actions, invents labels,
or trains/activates a model. Training remains a separate controlled promotion step.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

import torch
from torch import Tensor

from core24k.cognition.cycle import CognitiveCycle
from core24k.cognition.plan_feedback import PlanObservation
from core24k.data.cognitive_experiences import (
    CognitiveExperienceCorpus,
    CognitiveTrainingExample,
)
from core24k.learning.feedback import FeedbackStatus


def ingest_verified_plan_experience(
    cycle: CognitiveCycle,
    corpus: CognitiveExperienceCorpus,
    *,
    observation: PlanObservation,
    model: Any,
    durable_memory: Any,
    context: Any,
    input_ids: Tensor,
    example: CognitiveTrainingExample,
    occurred_at: datetime,
    attention_mask: Tensor | None = None,
    visual_inputs: Any = None,
    salience: float = 0.8,
    confidence: float = 1.0,
    support_count: int = 1,
):
    """Persist and ingest one plan experience, failing closed on any mismatch.

    Acceptance requires: verified ledger outcome + provenance, achieved goal,
    exact observed/planned action sequence, source/group/license rights binding,
    and a native memory encoder. A deferred memory is not silently treated as
    consolidated and therefore does not enter the training corpus.
    """
    if not isinstance(cycle, CognitiveCycle):
        raise TypeError("cycle must be a CognitiveCycle")
    if not isinstance(corpus, CognitiveExperienceCorpus):
        raise TypeError("corpus must be a CognitiveExperienceCorpus")
    if not isinstance(observation, PlanObservation):
        raise TypeError("observation must be a PlanObservation")
    if not isinstance(example, CognitiveTrainingExample):
        raise TypeError("example must be a CognitiveTrainingExample")
    if not isinstance(input_ids, Tensor) or input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("input_ids must contain exactly one tokenized experience")
    if not isinstance(occurred_at, datetime) or occurred_at.tzinfo is None:
        raise ValueError("occurred_at must be timezone-aware")

    assessment = cycle.learning_ledger.assess(observation.prediction_id)
    outcome = assessment.outcome
    if assessment.status is not FeedbackStatus.MATCH or outcome is None:
        raise PermissionError("only verified successful plan outcomes can be learned")
    if not outcome.verified or not outcome.provenance:
        raise PermissionError("verified outcome provenance is required")
    if not observation.goal_achieved:
        raise PermissionError("the observed final state did not achieve the plan goal")
    if not observation.action_sequence_match:
        raise PermissionError("observed actions do not exactly match the planned sequence")
    if observation.observed_actions != observation.expected_actions:
        raise PermissionError("observed action trace differs from the planned action trace")
    if not observation.expected_actions:
        raise ValueError("a plan experience must contain at least one action")
    if example.action_id != observation.expected_actions[0]:
        raise ValueError("training action label must match the plan's first action")
    if example.group_id != f"feedback:{observation.prediction_id}":
        raise ValueError("training group_id must bind to the observed plan")
    if example.source != outcome.source:
        raise ValueError("training source must match the verified outcome source")
    if not example.rights_verified or not example.license_id.strip():
        raise PermissionError("verified usage rights and license are required")
    if any(item.example_id == example.example_id for item in corpus.examples()):
        raise ValueError("duplicate example_id")
    canonical = " ".join(example.text.split())
    if any(" ".join(item.text.split()) == canonical for item in corpus.examples()):
        raise ValueError("duplicate canonical training text")

    accept = getattr(durable_memory, "accept_experience", None)
    if not callable(accept):
        raise TypeError("durable_memory must expose accept_experience")
    memory_result = accept(
        model=model,
        context=context,
        entry_id=f"plan:{observation.prediction_id}",
        input_ids=input_ids,
        source=outcome.source,
        license_id=example.license_id,
        rights_verified=True,
        salience=salience,
        confidence=confidence,
        support_count=support_count,
        occurred_at=occurred_at,
        attention_mask=attention_mask,
        visual_inputs=visual_inputs,
    )
    action = getattr(getattr(memory_result, "action", None), "value",
                     getattr(memory_result, "action", None))
    if action == "deferred":
        raise PermissionError("verified experience did not pass durable-memory retention")
    cycle.ingest_verified_training_feedback(
        corpus, prediction_id=observation.prediction_id, example=example,
    )
    return memory_result
