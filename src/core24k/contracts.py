"""Stable, framework-neutral contracts used by every engine and pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Protocol


class TaskType(str, Enum):
    TEXT_TO_IMAGE = "text_to_image"
    IMAGE_EDIT = "image_edit"
    IMAGE_TO_VIDEO = "image_to_video"
    TEXT_TO_VIDEO = "text_to_video"


class Modality(str, Enum):
    IMAGE = "image"
    VIDEO = "video"


@dataclass(frozen=True)
class EngineCapabilities:
    """Implementation-level capability declaration, separate from model manifests."""
    implementation_id: str
    modality: Modality
    tasks: tuple[TaskType, ...]

    def __post_init__(self) -> None:
        if not self.implementation_id.strip():
            raise ValueError("implementation_id is required")
        if not self.tasks or len(set(self.tasks)) != len(self.tasks):
            raise ValueError("capabilities require unique supported tasks")


@dataclass(frozen=True)
class ResourceRequirements:
    minimum_vram_mb: int = 0
    minimum_ram_mb: int = 0
    requires_gpu: bool = False
    supported_devices: tuple[str, ...] = ("cpu",)


@dataclass(frozen=True)
class ComponentLicense:
    name: str
    version: str
    license_id: str
    source_url: str
    artifact_kind: str
    reviewed: bool = False
    commercial_use_approved: bool = False
    notes: str = ""


@dataclass(frozen=True)
class ModelInfo:
    model_id: str
    version: str
    tasks: tuple[TaskType, ...]
    modality: Modality
    code_license: ComponentLicense
    weights_license: ComponentLicense
    dependencies: tuple[ComponentLicense, ...] = ()
    resources: ResourceRequirements = field(default_factory=ResourceRequirements)
    enabled: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GenerationRequest:
    task: TaskType
    prompt: str
    negative_prompt: str = ""
    reference_ids: tuple[str, ...] = ()
    pose_reference_id: str | None = None
    pose_sequence_reference_id: str | None = None
    face_reference_id: str | None = None
    character_id: str | None = None
    identity_profile_version: int | None = None
    seed: int | None = None
    width: int = 1024
    height: int = 1024
    frames: int | None = None
    fps: int | None = None
    parameters: Mapping[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.prompt.strip():
            raise ValueError("prompt must not be empty")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("width and height must be positive")
        if self.frames is not None and self.frames <= 0:
            raise ValueError("frames must be positive")
        if self.fps is not None and self.fps <= 0:
            raise ValueError("fps must be positive")
        if self.identity_profile_version is not None and (self.identity_profile_version < 1 or not self.character_id):
            raise ValueError("identity profile version requires a character ID and positive version")
        if self.character_id is not None and not self.character_id.strip():
            raise ValueError("character ID cannot be empty")
        if self.pose_reference_id and self.pose_sequence_reference_id:
            raise ValueError("use a pose anchor or a pose sequence, not both")
        if self.pose_sequence_reference_id is not None:
            if (
                not isinstance(self.pose_sequence_reference_id, str)
                or not self.pose_sequence_reference_id.strip()
                or len(self.pose_sequence_reference_id) > 128
            ):
                raise ValueError("pose_sequence_reference_id must be a bounded non-empty string")
            if self.task not in (TaskType.TEXT_TO_VIDEO, TaskType.IMAGE_TO_VIDEO):
                raise ValueError("pose sequences are only valid for video generation")
        if self.pose_sequence_reference_id and self.task not in (
            TaskType.IMAGE_TO_VIDEO, TaskType.TEXT_TO_VIDEO,
        ):
            raise ValueError("pose sequences are only valid for video tasks")
        if self.task in (TaskType.IMAGE_TO_VIDEO, TaskType.TEXT_TO_VIDEO):
            if self.frames is None or self.fps is None:
                raise ValueError("video tasks require frames and fps")


@dataclass(frozen=True)
class QualityDimension:
    name: str
    score: float
    passed: bool
    weight: float = 1.0
    details: str = ""

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise ValueError("quality score must be between 0 and 1")
        if self.weight < 0:
            raise ValueError("quality weight must not be negative")


@dataclass(frozen=True)
class QualityReport:
    dimensions: tuple[QualityDimension, ...]
    hard_failures: tuple[str, ...] = ()

    @property
    def accepted(self) -> bool:
        return not self.hard_failures and all(item.passed for item in self.dimensions)


@dataclass(frozen=True)
class GenerationResult:
    request_id: str
    model_id: str
    status: str
    artifacts: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    quality: QualityReport | None = None


class Engine(Protocol):
    @property
    def info(self) -> ModelInfo: ...
    @property
    def capabilities(self) -> EngineCapabilities: ...
    def supports(self, task: TaskType) -> bool: ...
    def generate(
        self, request: GenerationRequest, *, tenant_id: str | None = None,
        principal_context: Any | None = None,
    ) -> GenerationResult: ...


class ResourceProbe(Protocol):
    def available_vram_mb(self) -> int: ...
    def available_ram_mb(self) -> int: ...
    def device_type(self) -> str: ...
