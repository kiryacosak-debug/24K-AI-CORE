"""Bridge queued generation jobs to verified, preloaded model engines.

The runtime never downloads weights, accepts credentials in job payloads, or
returns provider URLs. Engines must return opaque private asset references.
"""
from __future__ import annotations
import re
from typing import Mapping
from core24k.contracts import GenerationRequest, TaskType
from core24k.jobs.engine import GenerationJob, JobOperation
from core24k.jobs.worker import BackendFailure, WorkerExecutionContext
from core24k.registry.models import VerifiedModelRegistry

_TASKS = {
    JobOperation.GENERATE: TaskType.TEXT_TO_IMAGE,
    JobOperation.EDIT: TaskType.IMAGE_EDIT,
}

class EngineJobBackend:
    """GenerationBackend implementation for one operation and verified registry."""
    def __init__(self, registry: VerifiedModelRegistry, operation: JobOperation) -> None:
        if operation not in _TASKS and operation is not JobOperation.VIDEO:
            raise ValueError("unsupported job operation")
        self.registry = registry
        self.operation = operation

    @staticmethod
    def _request(job: GenerationJob, task: TaskType) -> GenerationRequest:
        payload = dict(job.payload)
        allowed = {
            "prompt", "negative_prompt", "model_id", "width", "height", "seed",
            "frames", "fps", "reference_ids", "face_reference_id", "pose_reference_id",
            "pose_sequence_reference_id", "profile_id", "parameters",
        }
        unknown = set(payload) - allowed
        if unknown:
            raise BackendFailure("invalid_job_parameters", retryable=False)
        prompt = payload.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise BackendFailure("missing_prompt", retryable=False)
        negative_prompt = payload.get("negative_prompt", "")
        reference_ids = payload.get("reference_ids", ())
        pose_reference_id = payload.get("pose_reference_id")
        face_reference_id = payload.get("face_reference_id")
        pose_sequence_reference_id = payload.get("pose_sequence_reference_id")
        profile_id = payload.get("profile_id")
        parameters = payload.get("parameters", {})
        width, height = payload.get("width", 1024), payload.get("height", 1024)
        seed = payload.get("seed")
        frames, fps = payload.get("frames"), payload.get("fps")
        integer_values = (width, height) + (() if seed is None else (seed,))
        if any(isinstance(value, bool) or not isinstance(value, int) for value in integer_values):
            raise BackendFailure("invalid_job_parameters", retryable=False)
        if seed is not None and not 0 <= seed <= 2**63 - 1:
            raise BackendFailure("invalid_job_parameters", retryable=False)
        if frames is not None and (isinstance(frames, bool) or not isinstance(frames, int) or not 2 <= frames <= 128):
            raise BackendFailure("invalid_job_parameters", retryable=False)
        if fps is not None and (isinstance(fps, bool) or not isinstance(fps, int) or not 1 <= fps <= 120):
            raise BackendFailure("invalid_job_parameters", retryable=False)
        if not isinstance(negative_prompt, str) or len(negative_prompt) > 12000:
            raise BackendFailure("invalid_job_parameters", retryable=False)
        if not isinstance(reference_ids, (list, tuple)) or any(
            not isinstance(item, str) or not re.fullmatch(r"[A-Za-z0-9_-]{8,200}", item)
            for item in reference_ids
        ):
            raise BackendFailure("invalid_job_parameters", retryable=False)
        for reference in (pose_reference_id, face_reference_id, pose_sequence_reference_id, profile_id):
            if reference is not None and (
                not isinstance(reference, str)
                or not re.fullmatch(r"[A-Za-z0-9_-]{8,200}", reference)
            ):
                raise BackendFailure("invalid_job_parameters", retryable=False)
        if pose_sequence_reference_id is not None and (
            task not in (TaskType.TEXT_TO_VIDEO, TaskType.IMAGE_TO_VIDEO)
            or pose_reference_id is not None
        ):
            raise BackendFailure("invalid_job_parameters", retryable=False)
        if not isinstance(parameters, Mapping) or any(not isinstance(key, str) for key in parameters):
            raise BackendFailure("invalid_job_parameters", retryable=False)
        if task in (TaskType.TEXT_TO_IMAGE, TaskType.IMAGE_EDIT) and (frames is not None or fps is not None):
            raise BackendFailure("invalid_job_parameters", retryable=False)
        request_parameters = dict(parameters)
        if profile_id is not None:
            request_parameters["profile_id"] = profile_id
        try:
            request = GenerationRequest(
                task=task, prompt=prompt, negative_prompt=negative_prompt,
                reference_ids=tuple(reference_ids), pose_reference_id=pose_reference_id,
                face_reference_id=face_reference_id,
                pose_sequence_reference_id=pose_sequence_reference_id,
                seed=seed, width=width, height=height,
                frames=frames, fps=fps, parameters=request_parameters,
            )
            request.validate()
            return request
        except (TypeError, ValueError, OverflowError):
            raise BackendFailure("invalid_job_parameters", retryable=False) from None

    def execute(self, job: GenerationJob, context: WorkerExecutionContext) -> str:
        if job.operation is not self.operation:
            raise BackendFailure("operation_mismatch", retryable=False)
        model_id = job.payload.get("model_id", "default")
        if not isinstance(model_id, str) or not model_id.strip():
            raise BackendFailure("invalid_model_id", retryable=False)
        if context.cancellation_requested():
            raise BackendFailure("cancelled", retryable=False)
        task = _TASKS.get(self.operation)
        if self.operation is JobOperation.VIDEO:
            has_video_reference = any(
                job.payload.get(key)
                for key in ("reference_ids", "pose_reference_id", "pose_sequence_reference_id", "face_reference_id")
            )
            task = TaskType.IMAGE_TO_VIDEO if has_video_reference else TaskType.TEXT_TO_VIDEO
        request = self._request(job, task)
        try:
            engine = self.registry.resolve(model_id, task)
        except (LookupError, PermissionError, ValueError):
            raise BackendFailure("model_unavailable", retryable=False) from None
        try:
            result = engine.generate(request)
        except Exception:
            raise BackendFailure("inference_failed", retryable=True) from None
        if result.status.lower() not in {"ok", "success", "succeeded", "completed"}:
            raise BackendFailure("inference_failed", retryable=True)
        if result.model_id != model_id or not result.artifacts:
            raise BackendFailure("invalid_engine_result", retryable=False)
        asset_ref = result.artifacts[0]
        if not isinstance(asset_ref, str) or not re.fullmatch(r"[A-Za-z0-9_-]{8,200}", asset_ref):
            raise BackendFailure("invalid_artifact_reference", retryable=False)
        if context.cancellation_requested():
            raise BackendFailure("cancelled", retryable=False)
        return asset_ref

class InferenceRuntime:
    """Creates operation-specific worker backends from a single verified registry."""
    def __init__(self, registry: VerifiedModelRegistry) -> None:
        self.registry = registry

    def backend(self, operation: JobOperation) -> EngineJobBackend:
        return EngineJobBackend(self.registry, operation)

    def backends(self) -> Mapping[JobOperation, EngineJobBackend]:
        return {operation: self.backend(operation) for operation in JobOperation}
