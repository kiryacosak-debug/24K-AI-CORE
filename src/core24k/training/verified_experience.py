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
from core24k.data.persistent_experiences import CognitiveExperienceStore
from core24k.learning.feedback import FeedbackStatus


def ingest_verified_plan_experience(
    cycle: CognitiveCycle, corpus: CognitiveExperienceCorpus, *,
    observation: PlanObservation, model: Any, durable_memory: Any,
    context: PrincipalContext, input_ids: Tensor, example: CognitiveTrainingExample,
    occurred_at: datetime, experience_store: CognitiveExperienceStore | None = None,
    attention_mask: Tensor | None = None, visual_inputs: Any = None,
    images: Tensor | None = None, video_clips: Tensor | None = None,
    visual_asset_refs: dict[str, str] | None = None,
    video_asset_refs: dict[str, str] | None = None,
    salience: float = 0.8, confidence: float = 1.0, support_count: int = 1,
):
    """Persist verified successes and failures with non-ambiguous value labels."""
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
    if experience_store is not None and not isinstance(experience_store, CognitiveExperienceStore):
        raise TypeError("experience_store must implement CognitiveExperienceStore")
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

    positive = assessment.status is FeedbackStatus.MATCH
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
    if experience_store is not None and experience_store.contains(example, context=context):
        raise ValueError("duplicate experience already exists in the durable tenant corpus")

    accept = getattr(durable_memory, "accept_experience", None)
    if not callable(accept):
        raise TypeError("durable_memory must expose accept_experience")
    lifecycle_store = experience_store if all(callable(getattr(experience_store, name, None)) for name in ("stage", "mark_memory_committed", "mark_ready_for_training")) else None
    if video_clips is not None and lifecycle_store is None:
        raise PermissionError("video experiences require a durable lifecycle store to retain their verified asset reference")
    memory_entry_id = f"plan:{observation.prediction_id}"
    if lifecycle_store is not None:
        if visual_asset_refs is not None:
            if (
                not isinstance(visual_asset_refs, dict)
                or not visual_asset_refs
                or any(key not in {"face_reference_id", "pose_reference_id"} for key in visual_asset_refs)
                or any(not isinstance(value, str) or not value.strip() for value in visual_asset_refs.values())
            ):
                raise ValueError("visual_asset_refs must contain private face/pose asset IDs")
        if video_asset_refs is not None:
            if (
                not isinstance(video_asset_refs, dict)
                or not video_asset_refs
                or any(key not in {"clip_reference_id"} for key in video_asset_refs)
                or any(not isinstance(value, str) or not value.strip() for value in video_asset_refs.values())
            ):
                raise ValueError("video_asset_refs must contain a private clip_reference_id")
        if (visual_inputs is not None or images is not None) and visual_asset_refs is None:
            raise ValueError(
                "multimodal recovery requires private visual_asset_refs; raw tensors are not persisted"
            )
        if video_clips is not None and video_asset_refs is None:
            raise ValueError("video recovery requires a private video_asset_refs identifier; raw clips are not persisted")
        if video_asset_refs is not None and video_clips is None:
            raise ValueError("initial video consolidation requires resolved video_clips alongside durable asset IDs")
        if visual_asset_refs is not None and visual_inputs is None and images is None:
            raise ValueError(
                "initial multimodal consolidation requires resolved visual_inputs alongside durable asset IDs"
            )
        payload = {
            "format_version": 1,
            "entry_id": memory_entry_id,
            "input_ids": input_ids.detach().to(device="cpu", dtype=torch.long).tolist(),
            "attention_mask": (
                None if attention_mask is None
                else attention_mask.detach().to(device="cpu", dtype=torch.bool).tolist()
            ),
            "source": outcome.source,
            "license_id": example.license_id,
            "salience": float(salience),
            "confidence": float(confidence),
            "support_count": int(support_count),
            "occurred_at": occurred_at.isoformat(),
            "visual_asset_refs": visual_asset_refs,
            "video_asset_refs": video_asset_refs,
        }
        lifecycle_store.stage(example, context=context, memory_payload=payload)

    memory_result = accept(
        model=model, context=context, entry_id=memory_entry_id,
        input_ids=input_ids, source=outcome.source, license_id=example.license_id,
        rights_verified=True, salience=salience, confidence=confidence,
        support_count=support_count, occurred_at=occurred_at,
        attention_mask=attention_mask, visual_inputs=visual_inputs, images=images,
        video_clips=video_clips,
    )
    action = getattr(getattr(memory_result, "action", None), "value",
                     getattr(memory_result, "action", None))
    if action == "deferred":
        raise PermissionError("verified experience did not pass durable-memory retention")
    if lifecycle_store is not None:
        lifecycle_store.mark_memory_committed(example.example_id, context=context)
        lifecycle_store.mark_ready_for_training(example.example_id, context=context)
    elif experience_store is not None:
        experience_store.append(example, context=context)
    cycle.ingest_verified_training_feedback(
        corpus, prediction_id=observation.prediction_id, example=example,
    )
    return memory_result
