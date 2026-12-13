from datetime import datetime, timezone

import pytest

from core24k.cognition.beliefs import BeliefLedger, Evidence, Proposition
from core24k.memory.cognitive import CognitiveMemory
from core24k.memory.episodic import Episode, EpisodicMemory
from core24k.memory.semantic import Concept, SemanticRelation


NOW = datetime(2026, 12, 12, 9, tzinfo=timezone.utc)


def setup_memory() -> CognitiveMemory:
    memory = CognitiveMemory()
    memory.add_concept(Concept("core", "24K Core", "system"))
    memory.add_concept(Concept("memory", "Memory", "module"))
    return memory


def test_context_joins_concept_relations_evidence_and_episodes() -> None:
    memory = setup_memory()
    proposition = Proposition("24K Core", "contains", "Memory")
    evidence = Evidence("ev-1", proposition, "architecture-review", 0.95, NOW)
    memory.add_evidence(evidence)
    memory.add_relation(SemanticRelation(
        "rel-1", "core", "contains", "memory", "architecture-review", "ev-1"
    ))
    memory.record_episode(Episode(
        "event-1", NOW, "implemented", "core", ("developer",),
        "memory module added", "commit"
    ))
    context = memory.context_for("core")
    assert context.concept.label == "24K Core"
    assert [item.assertion_id for item in context.relations] == ["rel-1"]
    assert [item.event_id for item in context.episodes] == ["event-1"]
    assert [item.evidence_id for item in context.evidence] == ["ev-1"]


def test_relation_cannot_reference_unknown_evidence() -> None:
    memory = setup_memory()
    with pytest.raises(ValueError, match="absent from belief ledger"):
        memory.add_relation(SemanticRelation(
            "rel-1", "core", "contains", "memory", "source", "missing"
        ))
    assert len(memory.semantic) == 0


def test_relation_without_evidence_is_allowed_but_remains_unverified() -> None:
    memory = setup_memory()
    relation = SemanticRelation("rel-1", "core", "contains", "memory", "manual")
    memory.add_relation(relation)
    assert memory.assess_relation_evidence(relation) is None


def test_linked_relation_returns_belief_assessment_not_automatic_truth() -> None:
    memory = setup_memory()
    proposition = Proposition("24K Core", "contains", "Memory")
    memory.add_evidence(Evidence("ev-1", proposition, "source-a", 0.8, NOW))
    memory.add_evidence(Evidence(
        "ev-2", proposition, "source-b", 0.7, NOW, supports=False
    ))
    relation = SemanticRelation("rel-1", "core", "contains", "memory", "source-a", "ev-1")
    memory.add_relation(relation)
    assessment = memory.assess_relation_evidence(relation)
    assert assessment.status.value == "contested"


def test_unknown_concept_context_fails_explicitly() -> None:
    memory = setup_memory()
    with pytest.raises(KeyError):
        memory.context_for("missing")


def test_injected_stores_are_reused_without_copying() -> None:
    episodes = EpisodicMemory()
    beliefs = BeliefLedger()
    memory = CognitiveMemory(episodic=episodes, beliefs=beliefs)
    assert memory.episodic is episodes
    assert memory.beliefs is beliefs


def test_unified_retrieval_links_evidence_and_keeps_conflicts_visible():
    from core24k.memory.episodic import Episode
    from core24k.memory.retrieval import MemoryRecord

    memory = setup_memory()
    proposition = Proposition("24K Core", "contains", "Memory")
    memory.add_evidence(Evidence("ev-support", proposition, "source-a", 0.9, NOW))
    memory.add_evidence(Evidence(
        "ev-refute", proposition, "source-b", 0.8, NOW, supports=False
    ))
    memory.add_relation(SemanticRelation(
        "rel-contested", "core", "contains", "memory", "source-a",
        "ev-support", True, "tenant-a:model-a",
    ))
    memory.record_verified_episode(Episode(
        "episode-1", NOW, "implemented", "24K Core", ("builder",),
        "memory integrated", "verified-commit", "signed-ci",
    ), context_ref="tenant-a:model-a")
    memory.record_episode(Episode(
        "episode-unverified", NOW, "claimed", "24K Core", ("observer",),
        "memory works", "chat",
    ))
    memory.remember(MemoryRecord(
        memory_id="record-1", tenant_id="tenant-a",
        content="24K Core memory retrieval design notes",
        memory_type="documentation", source="repo-docs",
        license_id="license:repo", rights_verified=True,
        provenance="repository", created_at=NOW, tags=("memory",),
        confidence=0.8,
    ))

    hits = memory.retrieve_unified(
        "24K Core memory", context_ref="tenant-a:model-a",
        tenant_id="tenant-a", limit=20,
    )
    relation = next(item for item in hits if item.kind == "semantic_relation")
    assert relation.status == "contested"
    assert set(relation.evidence_ids) == {"ev-support", "ev-refute"}
    assert any(item.kind == "verified_episode" for item in hits)
    assert any(item.kind == "source_record" for item in hits)
    assert all(item.evidence_ids != ("episode-unverified",) for item in hits)


def test_unified_retrieval_never_crosses_tenant_for_source_records():
    from core24k.memory.retrieval import MemoryRecord

    memory = setup_memory()
    memory.remember(MemoryRecord(
        memory_id="private-b", tenant_id="tenant-b",
        content="private 24K Core memory",
        memory_type="note", source="private", license_id="license:b",
        rights_verified=True, provenance="private",
        created_at=NOW, tags=(), confidence=1.0,
    ))
    hits = memory.retrieve_unified(
        "24K Core memory", context_ref="tenant-a:model-a",
        tenant_id="tenant-a", limit=10,
    )
    assert all(item.source != "private" for item in hits)


def test_unified_retrieval_labels_evidence_free_relations_as_assumptions():
    memory = setup_memory()
    memory.add_relation(SemanticRelation(
        "rel-assumption", "core", "contains", "memory",
        "manual-note", None, True, "tenant-a:model-a",
    ))
    hits = memory.retrieve_unified(
        "24K Core memory", context_ref="tenant-a:model-a",
        tenant_id="tenant-a",
    )
    relation = next(item for item in hits if item.kind == "semantic_relation")
    assert relation.status == "assumption"
    assert relation.evidence_ids == ()
