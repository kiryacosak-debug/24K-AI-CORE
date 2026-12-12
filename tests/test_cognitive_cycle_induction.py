from datetime import datetime, timezone

import pytest

from core24k.cognition.beliefs import Evidence, Proposition
from core24k.cognition.cycle import CognitiveCycle
from core24k.learning.induction import InductionObservation
from core24k.memory.cognitive import CognitiveMemory
from core24k.memory.semantic import Concept

NOW = datetime(2026, 12, 12, 12, tzinfo=timezone.utc)


def _observations(*, verified=True):
    return tuple(
        InductionObservation(
            f"obs-{i}", "ctx", "24K Core", "contains", "Memory",
            "audited-source", verified,
        )
        for i in range(3)
    )


def test_cycle_induces_hypothesis_but_does_not_mutate_semantic_memory():
    memory = CognitiveMemory()
    memory.add_concept(Concept("core", "24K Core", "system"))
    memory.add_concept(Concept("memory", "Memory", "module"))
    cycle = CognitiveCycle(memory=memory)

    proposals = cycle.induce_relations(_observations())
    assert len(proposals) == 1
    assert proposals[0].status == "supported"
    assert len(memory.semantic) == 0


def test_cycle_acceptance_requires_matching_supported_belief_evidence():
    memory = CognitiveMemory()
    memory.add_concept(Concept("core", "24K Core", "system"))
    memory.add_concept(Concept("memory", "Memory", "module"))
    proposition = Proposition("24K Core", "contains", "Memory")
    memory.add_evidence(Evidence(
        "ev-memory", proposition, "audited-source", 0.99, NOW, True, "signed-evidence"
    ))
    cycle = CognitiveCycle(memory=memory)
    proposal = cycle.induce_relations(_observations())[0]

    relation = cycle.accept_induced_relation(
        proposal,
        assertion_id="assertion-1",
        subject_concept_id="core",
        object_concept_id="memory",
        evidence_id="ev-memory",
    )
    assert relation.evidence_id == "ev-memory"
    assert len(memory.semantic) == 1


def test_unverified_or_contested_induction_cannot_be_accepted():
    memory = CognitiveMemory()
    memory.add_concept(Concept("core", "24K Core", "system"))
    memory.add_concept(Concept("memory", "Memory", "module"))
    cycle = CognitiveCycle(memory=memory)
    assert cycle.induce_relations(_observations(verified=False)) == ()
    proposal = cycle.induce_relations(_observations())[0]
    with pytest.raises(ValueError, match="matching belief evidence"):
        cycle.accept_induced_relation(
            proposal, assertion_id="assertion-1",
            subject_concept_id="core", object_concept_id="memory",
            evidence_id="missing",
        )


def test_acceptance_without_cognitive_memory_fails_closed():
    cycle = CognitiveCycle()
    proposal = cycle.induce_relations(_observations())[0]
    with pytest.raises(RuntimeError, match="CognitiveMemory"):
        cycle.accept_induced_relation(
            proposal, assertion_id="assertion-1",
            subject_concept_id="core", object_concept_id="memory",
            evidence_id="ev",
        )
