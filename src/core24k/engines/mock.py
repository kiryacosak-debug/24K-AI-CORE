"""Deterministic CPU mock. It validates orchestration, not visual generation."""
from __future__ import annotations

from uuid import uuid4
from typing import Any

from ..contracts import (
    ComponentLicense, Engine, GenerationRequest, GenerationResult, ModelInfo,
    Modality, ResourceRequirements, TaskType,
)


class MockEngine(Engine):
    def __init__(self) -> None:
        approved = ComponentLicense(
            name="24K mock engine", version="0.1.0", license_id="MIT",
            source_url="https://github.com/kiryacosak-debug/24K-AI-CORE",
            artifact_kind="source", reviewed=True, commercial_use_approved=True,
            notes="Project-owned CPU test adapter; emits metadata only.",
        )
        self._info = ModelInfo(
            model_id="24k-mock-cpu", version="0.1.0",
            tasks=(TaskType.TEXT_TO_IMAGE, TaskType.IMAGE_EDIT),
            modality=Modality.IMAGE, code_license=approved, weights_license=approved,
            resources=ResourceRequirements(
                minimum_vram_mb=0, minimum_ram_mb=0, requires_gpu=False,
                supported_devices=("cpu",),
            ),
            enabled=True,
        )

    @property
    def info(self) -> ModelInfo:
        return self._info

    def supports(self, task: TaskType) -> bool:
        return task in self.info.tasks

    def generate(
        self, request: GenerationRequest, *, tenant_id: str | None = None,
        principal_context: Any | None = None,
    ) -> GenerationResult:
        request.validate()
        return GenerationResult(
            request_id=str(uuid4()), model_id=self.info.model_id, status="mock_complete",
            artifacts=(),
            metadata={
                "notice": "No image was generated; this is a CPU contract test.",
                "task": request.task.value,
                "prompt_length": len(request.prompt),
                "seed": request.seed,
            },
        )
