from core24k.auth.session import PrincipalContext, TenantScope
from core24k.profiles.access import ProfilePrincipal
from core24k.memory.cognitive import CognitiveMemory
from datetime import datetime, timezone

from core24k.cognition.beliefs import Evidence, Proposition
from core24k.memory.semantic import Concept, SemanticRelation
from core24k.memory.semantic_persistence import SQLiteSemanticMemoryStore


def principal(tenant: str) -> PrincipalContext:
    return PrincipalContext(
        principal=ProfilePrincipal(user_id=tenant, is_admin=False),
        tenant=TenantScope(tenant_id=tenant),
        issuer="test-issuer", audience="test-audience", expires_at=2_000_000_000,
    )


def test_semantic_graph_and_verified_episode_scope_survive_restart(tmp_path):
    store = SQLiteSemanticMemoryStore(tmp_path / "semantic.sqlite")
    context = principal("tenant-a")
    memory = CognitiveMemory()
    memory.add_concept(Concept("core", "24K Core", "system"))
    memory.add_concept(Concept("memory", "Memory", "module"))
    memory.add_evidence(Evidence(
        "evidence-1", Proposition("24K Core", "contains", "Memory"),
        "verified-source", 0.9, datetime.now(timezone.utc),
    ))
    memory.add_relation(SemanticRelation(
        "assertion-1", "core", "contains", "memory", "verified-source",
        "evidence-1", True, "tenant-a:model-a",
    ))
    memory._verified_episode_ids["tenant-a:model-a"] = {"episode-1", "episode-2"}

    assert store.save(memory, context=context, context_ref="tenant-a:model-a") == 1

    restored = CognitiveMemory()
    assert store.restore(restored, context=context, context_ref="tenant-a:model-a") == 1
    assert restored.semantic.concept("core").label == "24K Core"
    assert restored.semantic.relations(context_ref="tenant-a:model-a")[0].evidence_id == "evidence-1"
    assert restored.verified_episode_ids(context_ref="tenant-a:model-a") == ("episode-1", "episode-2")


def test_semantic_snapshots_are_isolated_by_tenant_and_context(tmp_path):
    store = SQLiteSemanticMemoryStore(tmp_path / "semantic.sqlite")
    memory = CognitiveMemory()
    memory.add_concept(Concept("only-a", "Private concept"))
    store.save(memory, context=principal("tenant-a"), context_ref="tenant-a:model-a")

    other = CognitiveMemory()
    assert store.restore(other, context=principal("tenant-b"), context_ref="tenant-a:model-a") == 0
    assert store.restore(other, context=principal("tenant-a"), context_ref="tenant-a:model-b") == 0
    assert other.semantic.concepts() == ()


def test_save_rejects_missing_authenticated_scope(tmp_path):
    store = SQLiteSemanticMemoryStore(tmp_path / "semantic.sqlite")
    try:
        store.save(CognitiveMemory(), context=None, context_ref="tenant-a:model-a")
    except TypeError as exc:
        assert "PrincipalContext" in str(exc)
    else:
        raise AssertionError("unauthenticated persistence must fail closed")


def test_multimodal_asset_links_survive_semantic_memory_restart(tmp_path):
    from core24k.memory.episodic import Episode

    store = SQLiteSemanticMemoryStore(tmp_path / "multimodal.sqlite")
    context = principal("tenant-mm")
    memory = CognitiveMemory()
    memory.record_verified_episode(Episode(
        "event-mm", datetime.now(timezone.utc), "verified_plan_outcome",
        "observe", ("core",), "success", "verified-monitor", "signed-proof",
        asset_refs=(("image", "private-image-9"), ("video", "private-video-4")),
    ), context_ref="tenant-mm:model-mm")
    assert store.save(memory, context=context, context_ref="tenant-mm:model-mm") == 1

    restored = CognitiveMemory()
    assert store.restore(restored, context=context, context_ref="tenant-mm:model-mm") == 1
    episode = restored.episodic.all()[0]
    assert episode.event_id == "event-mm"
    assert episode.modalities == ("image", "video")
    assert episode.asset_refs == (
        ("image", "private-image-9"), ("video", "private-video-4"),
    )
    assert restored.verified_episode_ids(context_ref="tenant-mm:model-mm") == ("event-mm",)
