from dataclasses import replace
from datetime import datetime, timezone

import pytest

from core24k.cognition.beliefs import Evidence, Proposition, BeliefStatus
from core24k.learning.hypothesis import HypothesisEvaluator
from core24k.learning.induction import ConceptInductionEngine, InductionObservation
from core24k.memory.cognitive import CognitiveMemory
from core24k.memory.semantic import Concept

NOW = datetime(2026, 12, 12, tzinfo=timezone.utc)


def build_proposal():
    observations = [
        InductionObservation(f"obs-{i}", "lab-a", "Water", "reduces", "Heat",
                             f"sensor-{i}", True)
        for i in range(3)
    ]
    return ConceptInductionEngine().induce(observations)[0]


def build_evaluation(proposal):
    observations = [
        InductionObservation(f"heldout-{i}", "lab-a", "Water", "reduces", "Heat",
                             f"independent-sensor-{i}", True)
        for i in range(3)
    ]
    return HypothesisEvaluator().evaluate(proposal, observations)


def build_memory():
    memory = CognitiveMemory()
    memory.add_concept(Concept("water", "Water", "substance"))
    memory.add_concept(Concept("heat", "Heat", "property"))
    return memory


def add_support(memory, *, evidence_id="ev-1", supports=True):
    memory.add_evidence(Evidence(
        evidence_id, Proposition("Water", "reduces", "Heat"),
        "reviewed-source", 0.9, NOW, supports=supports,
    ))


def test_acceptance_requires_explicit_call_matching_evidence_and_heldout_test():
    memory = build_memory()
    proposal = build_proposal()
    add_support(memory)
    assert len(memory.semantic) == 0
    relation = memory.accept_induced_relation(
        proposal, evaluation=build_evaluation(proposal), assertion_id="rel-1",
        subject_concept_id="water", object_concept_id="heat", evidence_id="ev-1",
    )
    assert relation.context_ref == "lab-a"
    assert relation.evidence_id == "ev-1"
    assert memory.semantic.relations(context_ref="lab-a") == (relation,)
    assert memory.assess_relation_evidence(relation).status is BeliefStatus.SUPPORTED


def test_contested_or_unsupported_proposal_cannot_be_accepted():
    memory = build_memory()
    proposal = build_proposal()
    evaluation = build_evaluation(proposal)
    with pytest.raises(ValueError, match="only supported"):
        memory.accept_induced_relation(
            replace(proposal, status="contested"), evaluation=evaluation,
            assertion_id="rel-1", subject_concept_id="water",
            object_concept_id="heat", evidence_id="ev-1",
        )


def test_conflicting_belief_evidence_blocks_acceptance():
    memory = build_memory()
    add_support(memory, evidence_id="ev-1", supports=True)
    add_support(memory, evidence_id="ev-2", supports=False)
    proposal = build_proposal()
    with pytest.raises(ValueError, match="supported and uncontested"):
        memory.accept_induced_relation(
            proposal, evaluation=build_evaluation(proposal), assertion_id="rel-1",
            subject_concept_id="water", object_concept_id="heat", evidence_id="ev-1",
        )
    assert len(memory.semantic) == 0


def test_wrong_concept_labels_and_unrelated_evidence_are_rejected():
    memory = build_memory()
    memory.add_concept(Concept("warmth", "Warmth", "property"))
    add_support(memory)
    proposal = build_proposal()
    evaluation = build_evaluation(proposal)
    with pytest.raises(ValueError, match="exactly match"):
        memory.accept_induced_relation(
            proposal, evaluation=evaluation, assertion_id="rel-1",
            subject_concept_id="water", object_concept_id="warmth", evidence_id="ev-1",
        )
    with pytest.raises(ValueError, match="supporting evidence"):
        memory.accept_induced_relation(
            proposal, evaluation=evaluation, assertion_id="rel-1",
            subject_concept_id="water", object_concept_id="heat", evidence_id="wrong",
        )
    assert len(memory.semantic) == 0
