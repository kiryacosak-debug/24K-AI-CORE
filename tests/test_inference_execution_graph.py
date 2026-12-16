import pytest

from core24k.inference.execution_graph import ExecutionGraph, StageSpec


def test_compiles_only_required_dependencies_in_stable_order():
    graph = ExecutionGraph([
        StageSpec("decode", "vae", "v1", ("denoise",), ram_mb=200),
        StageSpec("unused", "upscaler", "v1", ram_mb=900),
        StageSpec("encode", "text", "v2", ram_mb=100),
        StageSpec("denoise", "flow-dit", "v3", ("encode",), ram_mb=500, vram_mb=1200),
    ])
    plan = graph.compile(["decode"], available_ram_mb=512, available_vram_mb=2048)
    assert [x.spec.stage_id for x in plan.stages] == ["encode", "denoise", "decode"]
    assert plan.peak_ram_mb == 500
    assert plan.peak_vram_mb == 1200


def test_rejects_missing_dependencies_and_cycles():
    with pytest.raises(ValueError, match="unknown dependencies"):
        ExecutionGraph([StageSpec("a", "x", "1", ("missing",))])
    graph = ExecutionGraph([
        StageSpec("a", "x", "1", ("b",)),
        StageSpec("b", "y", "1", ("a",)),
    ])
    with pytest.raises(ValueError, match="cycle"):
        graph.compile(["a"], available_ram_mb=100, available_vram_mb=100)


def test_fingerprint_changes_when_component_revision_or_parameters_change():
    first = ExecutionGraph([
        StageSpec("encode", "text", "v1", parameters={"guidance": 4})
    ]).compile(["encode"], available_ram_mb=100, available_vram_mb=0)
    second = ExecutionGraph([
        StageSpec("encode", "text", "v2", parameters={"guidance": 4})
    ]).compile(["encode"], available_ram_mb=100, available_vram_mb=0)
    third = ExecutionGraph([
        StageSpec("encode", "text", "v1", parameters={"guidance": 5})
    ]).compile(["encode"], available_ram_mb=100, available_vram_mb=0)
    assert first.stages[0].cache_fingerprint != second.stages[0].cache_fingerprint
    assert first.stages[0].cache_fingerprint != third.stages[0].cache_fingerprint


def test_rejects_stage_that_exceeds_available_memory():
    graph = ExecutionGraph([StageSpec("denoise", "flow-dit", "v1", ram_mb=500, vram_mb=3000)])
    with pytest.raises(RuntimeError, match="VRAM"):
        graph.compile(["denoise"], available_ram_mb=1024, available_vram_mb=2048)


def test_rejects_non_json_parameters_and_non_finite_numbers():
    graph = ExecutionGraph([StageSpec("a", "x", "1", parameters={"bad": float("nan")})])
    with pytest.raises(ValueError):
        graph.compile(["a"], available_ram_mb=100, available_vram_mb=0)
