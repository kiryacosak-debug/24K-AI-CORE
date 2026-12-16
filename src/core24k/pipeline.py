"""Small orchestration layer. Specialized validators plug in without model coupling."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .contracts import Engine, GenerationRequest, GenerationResult, QualityReport
from .runtime import RuntimeManager


class OutputValidator(Protocol):
    def validate(self, request: GenerationRequest, result: GenerationResult) -> QualityReport: ...


@dataclass
class GenerationPipeline:
    runtime: RuntimeManager
    validator: OutputValidator | None = None

    def execute(self, engine: Engine, request: GenerationRequest) -> GenerationResult:
        result = self.runtime.run(engine, request)
        if self.validator is None:
            return result
        report = self.validator.validate(request, result)
        return GenerationResult(
            request_id=result.request_id,
            model_id=result.model_id,
            status="accepted" if report.accepted else "rejected_by_quality_gate",
            artifacts=result.artifacts if report.accepted else (),
            metadata=result.metadata,
            quality=report,
        )
