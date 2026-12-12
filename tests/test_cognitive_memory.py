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
