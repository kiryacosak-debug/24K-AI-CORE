from threading import Event

import pytest

from core24k.inference.execution_graph import ExecutionGraph, StageSpec
from core24k.inference.executor import (
    ExecutionCancelled,
    ExecutionGraphExecutor,
    InMemoryStageCache,
    StageExecutionError,
)


def _graph(*, downstream_cacheable=True, encoder_cacheable=True):
    return ExecutionGraph([
        StageSpec("encode", "encoder", "v1", parameters={"scale": 2}, cacheable=encoder_cacheable),
        StageSpec(
            "render", "renderer", "v3", ("encode",),
            parameters={"format": "png"}, cacheable=downstream_cacheable,
        ),
    ]).compile(["render"], available_ram_mb=1024, available_vram_mb=1024)


def test_executes_dependencies_in_order_and_returns_requested_output():
    calls = []
    def encode(inputs, parameters):
        calls.append("encode")
        return {"latent": parameters["scale"] * 4}
    def render(inputs, parameters):
        calls.append("render")
        assert inputs["encode"]["latent"] == 8
        return {"image": b"PNG:" + parameters["format"].encode()}
    executor = ExecutionGraphExecutor({"encoder": encode, "renderer": render})
    result = executor.execute(_graph(), cache_namespace="tenant-a")
    assert calls == ["encode", "render"]
    assert result.outputs == {"render": {"image": b"PNG:png"}}
    assert result.executed_stages == 2
    assert result.cache_hits == 0


def test_reuses_cache_only_when_dependency_outputs_match():
    cache = InMemoryStageCache()
    calls = {"encode": 0, "render": 0}
    scale = {"value": 2}
    def encode(inputs, parameters):
        calls["encode"] += 1
        return {"latent": scale["value"] * parameters["scale"]}
    def render(inputs, parameters):
        calls["render"] += 1
        return {"image": str(inputs["encode"]["latent"])}
    executor = ExecutionGraphExecutor(
        {"encoder": encode, "renderer": render}, cache=cache
    )
    graph = _graph(encoder_cacheable=False)
    first = executor.execute(graph, cache_namespace="tenant-a")
    second = executor.execute(graph, cache_namespace="tenant-a")
    assert first.outputs == second.outputs
    assert calls == {"encode": 2, "render": 1}
    assert second.cache_hits == 1

    scale["value"] = 9
    third = executor.execute(graph, cache_namespace="tenant-a")
    assert third.outputs["render"]["image"] == "18"
    assert calls == {"encode": 3, "render": 2}
    assert third.cache_hits == 0


def test_non_cacheable_stage_executes_every_time():
    calls = []
    executor = ExecutionGraphExecutor({
        "encoder": lambda inputs, params: {"x": 1},
        "renderer": lambda inputs, params: calls.append("render") or {"x": 2},
    }, cache=InMemoryStageCache())
    executor.execute(_graph(downstream_cacheable=False), cache_namespace="tenant-a")
    result = executor.execute(_graph(downstream_cacheable=False), cache_namespace="tenant-a")
    assert calls == ["render", "render"]
    assert result.cache_hits == 1


def test_rejects_missing_component_handler_before_running_any_stage():
    calls = []
    executor = ExecutionGraphExecutor({
        "encoder": lambda inputs, params: calls.append("encode") or {"x": 1},
    })
    with pytest.raises(ValueError, match="no handlers registered"):
        executor.execute(_graph(), cache_namespace="tenant-a")
    assert calls == []


def test_cancellation_stops_before_first_stage():
    cancel = Event()
    cancel.set()
    executor = ExecutionGraphExecutor({
        "encoder": lambda inputs, params: {"x": 1},
        "renderer": lambda inputs, params: {"x": 2},
    })
    with pytest.raises(ExecutionCancelled):
        executor.execute(_graph(), cache_namespace="tenant-a", cancel=cancel)


def test_stage_failure_identifies_stage_and_preserves_cause():
    def broken(inputs, parameters):
        raise RuntimeError("decoder offline")
    executor = ExecutionGraphExecutor({
        "encoder": broken,
        "renderer": lambda inputs, params: {"x": 2},
    })
    with pytest.raises(StageExecutionError, match="encode") as error:
        executor.execute(_graph(), cache_namespace="tenant-a")
    assert isinstance(error.value.__cause__, RuntimeError)


def test_rejects_non_deterministic_artifact_types_and_non_finite_values():
    executor = ExecutionGraphExecutor({
        "encoder": lambda inputs, params: {"bad": object()},
        "renderer": lambda inputs, params: {"x": 2},
    })
    with pytest.raises(StageExecutionError, match="unsupported stage artifact type"):
        executor.execute(_graph(), cache_namespace="tenant-a")

    executor = ExecutionGraphExecutor({
        "encoder": lambda inputs, params: {"bad": float("nan")},
        "renderer": lambda inputs, params: {"x": 2},
    })
    with pytest.raises(StageExecutionError, match="non-finite"):
        executor.execute(_graph(), cache_namespace="tenant-a")


def test_cache_isolated_between_tenant_namespaces():
    calls = []
    cache = InMemoryStageCache()
    executor = ExecutionGraphExecutor({
        "encoder": lambda inputs, params: calls.append("encode") or {"x": len(calls)},
        "renderer": lambda inputs, params: {"x": inputs["encode"]["x"]},
    }, cache=cache)
    graph = _graph()
    tenant_a_first = executor.execute(graph, cache_namespace="tenant-a")
    tenant_b = executor.execute(graph, cache_namespace="tenant-b")
    tenant_a_again = executor.execute(graph, cache_namespace="tenant-a")
    assert tenant_a_first.outputs == tenant_a_again.outputs
    assert tenant_b.outputs != tenant_a_first.outputs
    assert calls == ["encode", "encode"]


def test_cache_namespace_must_be_explicit_and_non_empty():
    executor = ExecutionGraphExecutor({
        "encoder": lambda inputs, params: {"x": 1},
        "renderer": lambda inputs, params: {"x": 2},
    })
    with pytest.raises(ValueError, match="cache_namespace"):
        executor.execute(_graph(), cache_namespace=" ")
