"""Deterministic executor for CORE's compiled stage graphs.

The executor owns dependency ordering, cache identity, cancellation and result
accounting. Model-specific work remains behind registered stage handlers.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
from threading import Event, RLock
from typing import Any, Mapping, Protocol, Sequence

from core24k.inference.execution_graph import CompiledExecutionGraph, PlannedStage


Artifact = Any
StageOutputs = Mapping[str, Artifact]
StageInputs = Mapping[str, StageOutputs]


class StageHandler(Protocol):
    def __call__(
        self,
        inputs: StageInputs,
        parameters: Mapping[str, Any],
    ) -> StageOutputs: ...


class StageCache(Protocol):
    def get(self, key: str) -> StageOutputs | None: ...
    def put(self, key: str, value: StageOutputs) -> None: ...


class ExecutionCancelled(RuntimeError):
    """Raised when a caller cancels a graph before the next stage begins."""


class StageExecutionError(RuntimeError):
    """Adds the failed stage identity without hiding the original exception."""


@dataclass(frozen=True)
class StageExecutionRecord:
    stage_id: str
    cache_key: str
    cache_hit: bool
    output_digest: str


@dataclass(frozen=True)
class GraphExecutionResult:
    outputs: Mapping[str, StageOutputs]
    records: tuple[StageExecutionRecord, ...]

    @property
    def cache_hits(self) -> int:
        return sum(record.cache_hit for record in self.records)

    @property
    def executed_stages(self) -> int:
        return sum(not record.cache_hit for record in self.records)


def _digest_value(value: Artifact) -> str:
    """Hash supported artifact values without relying on repr() or object IDs."""
    if value is None:
        payload = b"null"
    elif isinstance(value, bool):
        payload = b"bool:true" if value else b"bool:false"
    elif isinstance(value, int):
        payload = b"int:" + str(value).encode("ascii")
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("stage outputs cannot contain non-finite floats")
        payload = b"float:" + value.hex().encode("ascii")
    elif isinstance(value, str):
        payload = b"str:" + value.encode("utf-8")
    elif isinstance(value, bytes):
        payload = b"bytes:" + value
    elif isinstance(value, (list, tuple)):
        parts = [_digest_value(item) for item in value]
        payload = b"sequence:" + json.dumps(parts, separators=(",", ":")).encode("ascii")
    elif isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("artifact mapping keys must be strings")
        parts = [(key, _digest_value(value[key])) for key in sorted(value)]
        payload = b"mapping:" + json.dumps(
            parts, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
    else:
        raise TypeError(
            "unsupported stage artifact type; use bytes, text, finite numbers, "
            "sequences, or string-keyed mappings"
        )
    return hashlib.sha256(payload).hexdigest()


def _outputs_digest(outputs: StageOutputs) -> str:
    if not isinstance(outputs, Mapping):
        raise TypeError("stage handler must return a mapping of named artifacts")
    if any(not isinstance(key, str) or not key.strip() for key in outputs):
        raise ValueError("stage output names must be non-empty strings")
    return _digest_value(dict(outputs))


class InMemoryStageCache:
    """Thread-safe test/development cache; process-local and non-durable."""

    def __init__(self) -> None:
        self._values: dict[str, StageOutputs] = {}
        self._lock = RLock()

    def get(self, key: str) -> StageOutputs | None:
        with self._lock:
            value = self._values.get(key)
            return deepcopy(value) if value is not None else None

    def put(self, key: str, value: StageOutputs) -> None:
        _outputs_digest(value)
        with self._lock:
            self._values[key] = deepcopy(dict(value))

    def __len__(self) -> int:
        with self._lock:
            return len(self._values)


class ExecutionGraphExecutor:
    """Execute a compiled graph sequentially with dependency-aware caching.

    Cache keys include the compiled stage fingerprint and the actual output
    digests of all dependencies. This prevents stale reuse when a dependency
    produces different content under an otherwise identical plan.
    """

    def __init__(
        self,
        handlers: Mapping[str, StageHandler],
        *,
        cache: StageCache | None = None,
    ) -> None:
        if not handlers:
            raise ValueError("at least one stage handler is required")
        self._handlers = dict(handlers)
        self._cache = cache

    @staticmethod
    def _cache_key(stage: PlannedStage, dependency_digests: Sequence[tuple[str, str]]) -> str:
        payload = {
            "stage_fingerprint": stage.cache_fingerprint,
            "dependency_outputs": list(dependency_digests),
        }
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def execute(
        self,
        graph: CompiledExecutionGraph,
        *,
        cache_namespace: str,
        cancel: Event | None = None,
    ) -> GraphExecutionResult:
        if not isinstance(cache_namespace, str) or not cache_namespace.strip():
            raise ValueError("cache_namespace must be a non-empty tenant or data-scope identifier")
        required_components = {item.spec.component_id for item in graph.stages}
        missing = required_components - self._handlers.keys()
        if missing:
            raise ValueError(f"no handlers registered for components: {sorted(missing)}")

        stage_outputs: dict[str, StageOutputs] = {}
        output_digests: dict[str, str] = {}
        records: list[StageExecutionRecord] = []

        for planned in graph.stages:
            if cancel is not None and cancel.is_set():
                raise ExecutionCancelled("execution cancelled before next stage")

            spec = planned.spec
            dependency_digests = tuple(
                (dependency, output_digests[dependency])
                for dependency in sorted(spec.depends_on)
            )
            scoped_key = self._cache_key(planned, dependency_digests)
            cache_key = hashlib.sha256(
                (cache_namespace.strip() + ":" + scoped_key).encode("utf-8")
            ).hexdigest()
            cached = self._cache.get(cache_key) if spec.cacheable and self._cache else None

            if cached is not None:
                outputs = cached
                cache_hit = True
            else:
                dependency_outputs = deepcopy({
                    dependency: stage_outputs[dependency]
                    for dependency in spec.depends_on
                })
                try:
                    outputs = self._handlers[spec.component_id](
                        dependency_outputs, spec.parameters
                    )
                    digest = _outputs_digest(outputs)
                    outputs = deepcopy(dict(outputs))
                except Exception as exc:
                    raise StageExecutionError(
                        f"stage {spec.stage_id!r} ({spec.component_id!r}) failed: {exc}"
                    ) from exc
                cache_hit = False
                if spec.cacheable and self._cache is not None:
                    self._cache.put(cache_key, outputs)

            digest = _outputs_digest(outputs)
            stage_outputs[spec.stage_id] = outputs
            output_digests[spec.stage_id] = digest
            records.append(StageExecutionRecord(
                stage_id=spec.stage_id,
                cache_key=cache_key,
                cache_hit=cache_hit,
                output_digest=digest,
            ))

        requested = {
            stage_id: stage_outputs[stage_id]
            for stage_id in graph.requested_outputs
        }
        return GraphExecutionResult(outputs=requested, records=tuple(records))
