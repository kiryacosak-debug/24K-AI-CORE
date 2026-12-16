"""Native, deterministic compiler for multi-component generation workflows.

This module plans CORE-owned stages. It does not download, execute, or wrap
third-party models; concrete engines remain behind the existing Engine contract.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class StageSpec:
    stage_id: str
    component_id: str
    component_revision: str
    depends_on: tuple[str, ...] = ()
    parameters: Mapping[str, Any] = field(default_factory=dict)
    ram_mb: int = 0
    vram_mb: int = 0
    cacheable: bool = True

    def __post_init__(self) -> None:
        if not self.stage_id.strip() or not self.component_id.strip():
            raise ValueError("stage_id and component_id are required")
        if not self.component_revision.strip():
            raise ValueError("component_revision is required")
        if len(set(self.depends_on)) != len(self.depends_on):
            raise ValueError("stage dependencies must be unique")
        if self.stage_id in self.depends_on:
            raise ValueError("a stage cannot depend on itself")
        if self.ram_mb < 0 or self.vram_mb < 0:
            raise ValueError("stage memory requirements cannot be negative")


@dataclass(frozen=True)
class PlannedStage:
    spec: StageSpec
    cache_fingerprint: str
    dependency_fingerprints: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class CompiledExecutionGraph:
    stages: tuple[PlannedStage, ...]
    requested_outputs: tuple[str, ...]
    peak_ram_mb: int
    peak_vram_mb: int


class ExecutionGraph:
    """Validates and compiles a dependency graph into a stable execution order.

    Only dependencies required by requested outputs are included. Stages are
    currently planned sequentially, so peak memory is the maximum single-stage
    requirement, not the sum of every component in the full model family.
    """

    def __init__(self, stages: Sequence[StageSpec]) -> None:
        self._stages: dict[str, StageSpec] = {}
        for stage in stages:
            if stage.stage_id in self._stages:
                raise ValueError(f"duplicate stage_id: {stage.stage_id}")
            self._stages[stage.stage_id] = stage
        for stage in self._stages.values():
            missing = set(stage.depends_on) - self._stages.keys()
            if missing:
                raise ValueError(
                    f"stage {stage.stage_id!r} has unknown dependencies: {sorted(missing)}"
                )

    @staticmethod
    def _fingerprint(payload: Mapping[str, Any]) -> str:
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def compile(
        self,
        requested_outputs: Sequence[str],
        *,
        available_ram_mb: int,
        available_vram_mb: int,
    ) -> CompiledExecutionGraph:
        if not requested_outputs:
            raise ValueError("at least one requested output is required")
        if available_ram_mb < 0 or available_vram_mb < 0:
            raise ValueError("available memory cannot be negative")
        targets = tuple(dict.fromkeys(requested_outputs))
        unknown = set(targets) - self._stages.keys()
        if unknown:
            raise ValueError(f"unknown requested outputs: {sorted(unknown)}")

        required: set[str] = set()

        def include(stage_id: str) -> None:
            if stage_id in required:
                return
            required.add(stage_id)
            for dependency in self._stages[stage_id].depends_on:
                include(dependency)

        for target in targets:
            include(target)

        pending = set(required)
        completed: set[str] = set()
        ordered: list[PlannedStage] = []
        fingerprints: dict[str, str] = {}
        while pending:
            ready = sorted(
                stage_id for stage_id in pending
                if set(self._stages[stage_id].depends_on).issubset(completed)
            )
            if not ready:
                raise ValueError("execution graph contains a dependency cycle")
            for stage_id in ready:
                spec = self._stages[stage_id]
                if spec.ram_mb > available_ram_mb:
                    raise RuntimeError(
                        f"stage {stage_id!r} requires {spec.ram_mb} MB RAM; "
                        f"only {available_ram_mb} MB is available"
                    )
                if spec.vram_mb > available_vram_mb:
                    raise RuntimeError(
                        f"stage {stage_id!r} requires {spec.vram_mb} MB VRAM; "
                        f"only {available_vram_mb} MB is available"
                    )
                dependency_fingerprints = tuple(
                    (dep, fingerprints[dep]) for dep in sorted(spec.depends_on)
                )
                fingerprint = self._fingerprint({
                    "stage_id": spec.stage_id,
                    "component_id": spec.component_id,
                    "component_revision": spec.component_revision,
                    "parameters": spec.parameters,
                    "dependencies": dependency_fingerprints,
                })
                if not spec.cacheable:
                    fingerprint = self._fingerprint({
                        "cache_disabled_stage_fingerprint": fingerprint,
                        "cacheable": False,
                    })
                fingerprints[stage_id] = fingerprint
                ordered.append(PlannedStage(spec, fingerprint, dependency_fingerprints))
                pending.remove(stage_id)
                completed.add(stage_id)

        return CompiledExecutionGraph(
            stages=tuple(ordered),
            requested_outputs=targets,
            peak_ram_mb=max((x.spec.ram_mb for x in ordered), default=0),
            peak_vram_mb=max((x.spec.vram_mb for x in ordered), default=0),
        )
