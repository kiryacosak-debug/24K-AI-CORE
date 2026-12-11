"""Explicit engine registry; no implicit fallback to paid or unreviewed engines."""
from __future__ import annotations

from .contracts import Engine, TaskType


class ModelRegistry:
    def __init__(self) -> None:
        self._engines: dict[str, Engine] = {}

    def register(self, engine: Engine) -> None:
        model_id = engine.info.model_id
        if model_id in self._engines:
            raise ValueError(f"engine already registered: {model_id}")
        self._engines[model_id] = engine

    def get(self, model_id: str) -> Engine:
        try:
            return self._engines[model_id]
        except KeyError as exc:
            raise LookupError(f"unknown engine: {model_id}") from exc

    def compatible(self, task: TaskType) -> tuple[Engine, ...]:
        return tuple(
            engine for engine in self._engines.values()
            if engine.supports(task) and engine.info.enabled
        )

    def all(self) -> tuple[Engine, ...]:
        return tuple(self._engines.values())
