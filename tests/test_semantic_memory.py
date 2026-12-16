import pytest

from core24k.memory.semantic import Concept, SemanticMemory, SemanticRelation


def relation(assertion_id: str, subject: str = "core", predicate: str = "contains",
             object_id: str = "memory", *, polarity: bool = True,
             evidence_id: str | None = "ev-1") -> SemanticRelation:
    return SemanticRelation(assertion_id, subject, predicate, object_id,
                            "unit-test", evidence_id, polarity)


def build_memory() -> SemanticMemory:
    memory = SemanticMemory()
    memory.add_concept(Concept("core", "24K Core", "system"))
    memory.add_concept(Concept("memory", "Memory", "module"))
    memory.add_concept(Concept("planner", "Planner", "module"))
    return memory


def test_add_and_query_directed_relations_with_provenance() -> None:
    memory = build_memory()
    memory.add_relation(relation("a1"))
    result = memory.relations(subject_id="core", predicate="contains", evidence_id="ev-1")
    assert len(result) == 1
    assert result[0].object_id == "memory"
    assert memory.neighbors("core")[0][1].label == "Memory"


def test_contradictory_assertions_are_preserved() -> None:
    memory = build_memory()
    memory.extend_relations((
        relation("a1", object_id="memory", polarity=True),
        relation("a2", object_id="memory", polarity=False, evidence_id="ev-2"),
    ))
    assert len(memory.relations(subject_id="core")) == 2
    assert len(memory.relations(polarity=True)) == 1
    assert len(memory.relations(polarity=False)) == 1


def test_relations_require_existing_concepts() -> None:
    memory = build_memory()
    with pytest.raises(ValueError):
        memory.add_relation(relation("missing", object_id="unknown"))
    assert len(memory) == 0


def test_duplicate_concept_id_cannot_be_rebound() -> None:
    memory = build_memory()
    with pytest.raises(ValueError):
        memory.add_concept(Concept("core", "Different system", "system"))


def test_duplicate_assertion_id_rejected_without_partial_batch_write() -> None:
    memory = build_memory()
    with pytest.raises(ValueError):
        memory.extend_relations((relation("same"), relation("same", predicate="uses")))
    assert len(memory) == 0


def test_neighbor_lookup_is_outgoing_and_unknown_id_fails() -> None:
    memory = build_memory()
    memory.add_relation(relation("a1"))
    assert memory.neighbors("memory") == ()
    with pytest.raises(KeyError):
        memory.neighbors("unknown")


def test_relation_validation_rejects_non_boolean_polarity() -> None:
    with pytest.raises(ValueError):
        SemanticRelation("a", "s", "p", "o", "source", polarity="yes")  # type: ignore[arg-type]
