from datetime import datetime, timezone

from core24k.cognition.beliefs import Evidence, Proposition
from core24k.memory.cognitive import CognitiveMemory
from core24k.memory.semantic import Concept, SemanticRelation


def test_semantic_context_retrieves_only_supported_scoped_facts():
    memory = CognitiveMemory()
    memory.add_concept(Concept("core", "24K CORE", "system"))
    memory.add_concept(Concept("memory", "semantic memory", "module"))
    memory.add_evidence(Evidence(
        "evidence-a", Proposition("24K CORE", "uses", "semantic memory"),
        "verified-run", 0.95, datetime.now(timezone.utc),
    ))
    memory.add_relation(SemanticRelation(
        "assertion-a", "core", "uses", "memory", "verified-run",
        "evidence-a", True, "tenant-a:model-a",
    ))
    memory.add_relation(SemanticRelation(
        "assertion-b", "core", "uses", "memory", "other-run",
        "evidence-a", True, "tenant-b:model-a",
    ))

    result = memory.semantic_context_text(
        "How does 24K CORE use semantic memory?",
        context_ref="tenant-a:model-a",
    )

    assert "24K CORE uses semantic memory" in result
    assert "evidence-a" in result
    assert memory.semantic_context_text(
        "How does 24K CORE use semantic memory?",
        context_ref="tenant-b:model-a",
    ) == ""


def test_semantic_context_excludes_contested_claims():
    memory = CognitiveMemory()
    memory.add_concept(Concept("a", "Alpha"))
    memory.add_concept(Concept("b", "Beta"))
    now = datetime.now(timezone.utc)
    proposition = Proposition("Alpha", "connects_to", "Beta")
    memory.add_evidence(Evidence("support", proposition, "source-a", 0.9, now))
    memory.add_evidence(Evidence(
        "refute", proposition, "source-b", 0.8, now, supports=False,
    ))
    memory.add_relation(SemanticRelation(
        "edge", "a", "connects_to", "b", "source-a",
        "support", True, "tenant-a:model-a",
    ))

    assert memory.semantic_context_text(
        "Alpha connects to Beta",
        context_ref="tenant-a:model-a",
    ) == ""
