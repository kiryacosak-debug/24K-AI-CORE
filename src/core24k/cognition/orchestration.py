"""Central task router for the integrated 24K cognitive runtime.

The orchestrator does not replace specialist subsystems. It coordinates the
existing perception, memory, reasoning, planning, and generation paths through
one authenticated entry point and exposes the resulting audit signals.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class CognitiveOrchestrationResult:
    """One routed cognitive operation with its available safety/audit signals."""

    task: str
    result: Any
    memory_hits: tuple[Any, ...] = ()
    metacognitive_assessment: Any | None = None

    @property
    def deferred(self) -> bool:
        if bool(getattr(self.result, "decision_deferred", False)):
            return True
        assessment = self.metacognitive_assessment
        return (
            assessment is not None
            and getattr(getattr(assessment, "disposition", None), "value", None)
            != "proceed"
        )


class CognitiveOrchestrator:
    """Coordinate all currently supported user-facing cognitive pathways.

    Each task delegates to the canonical NativeCognitiveSystem method, so
    tenant authorization, memory scoping, metacognitive gating, candidate
    isolation, promotion policy, and specialist subsystem contracts remain
    enforced at their source. Learning is routed here but never auto-activated.
    """

    TASKS = frozenset({"cycle", "thought", "conversation", "reasoning", "generation", "learning", "tool"})

    def __init__(self, system: Any) -> None:
        if system is None:
            raise TypeError("system is required")
        self.system = system

    def execute(self, task: str, *, context: Any, **options: Any) -> CognitiveOrchestrationResult:
        if not isinstance(task, str) or task not in self.TASKS:
            raise ValueError(f"task must be one of: {', '.join(sorted(self.TASKS))}")
        if context is None:
            raise ValueError("authenticated context is required")

        if task == "tool":
            result = self.system.execute_tool(context=context, **options)
            return CognitiveOrchestrationResult(task=task, result=result)

        if task == "learning":
            # Candidate training remains isolated and promotion-gated inside the
            # system. Activation is opt-in and defaults to False there.
            result = self.system.train_and_release(context=context, **options)
            return CognitiveOrchestrationResult(task=task, result=result)

        if task in {"cycle", "thought"}:
            # The full user-facing cycle performs scoped memory retrieval,
            # native multimodal response generation, and returns an audit trail.
            result = self.system.think(context=context, **options)
            return CognitiveOrchestrationResult(
                task=task,
                result=result,
                memory_hits=tuple(result.memory_hits),
            )
        if task == "conversation":
            result = self.system.converse(context=context, **options)
            return CognitiveOrchestrationResult(task=task, result=result)
        if task == "reasoning":
            result = self.system.reason(context=context, **options)
            return CognitiveOrchestrationResult(
                task=task,
                result=result,
                metacognitive_assessment=getattr(
                    result, "metacognitive_assessment", None,
                ),
            )
        result = self.system.generate(context=context, **options)
        return CognitiveOrchestrationResult(task=task, result=result)
