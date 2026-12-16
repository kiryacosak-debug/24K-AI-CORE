from datetime import datetime, timezone

import pytest

from core24k.cognition.beliefs import Evidence, Proposition
from core24k.cognition.cycle import CognitiveCycle
from core24k.learning.hypothesis import HypothesisStatus
from core24k.learning.induction import InductionObservation
from core24k.memory.cognitive import CognitiveMemory
from core24k.memory.semantic import Concept

NOW = datetime(2026, 12, 12, 12, tzinfo=timezone.utc)


def _observations(prefix, *, polarity=True, verified=True, context="ctx"):
    return tuple(
        InductionObservation(
            f"{prefix}-{i}", context, "24K Core", "contains", "Memory",
            "audited-source", verified, polarity,
        )
        for i in range(3)
    )


def _cycle():
    memory = CognitiveMemory()
    memory.add_concept(Concept("core", "24K Core", "system"))
    memory.add_concept(Concept("memory", "Memory", "module"))
    memory.add_evidence(Evidence(
        "ev-memory", Proposition("24K Core", "contains", "Memory"),
        "audited-source", 0.99, NOW, True, "signed-evidence",
    ))
    return CognitiveCycle(memory=memory), memory


def test_hypothesis_must_pass_independent_held_out_evaluation_before_acceptance():
    cycle, memory = _cycle()
    proposal = cycle.induce_relations(_observations("train"))[0]
    with pytest.raises(TypeError):
        cycle.accept_induced_relation(
            proposal, evaluation=None, assertion_id="a1",
            subject_concept_id="core", object_concept_id="memory",
            evidence_id="ev-memory",
        )
    evaluation = cycle.evaluate_induced_relation(proposal, _observations("test"))
    assert evaluation.status is HypothesisStatus.SUPPORTED
    relation = cycle.accept_induced_relation(
        proposal, evaluation=evaluation, assertion_id="a1",
        subject_concept_id="core", object_concept_id="memory",
        evidence_id="ev-memory",
    )
    assert relation.evidence_id == "ev-memory"
    assert len(memory.semantic) == 1


def test_held_out_contradiction_blocks_relation_acceptance():
    cycle, memory = _cycle()
    proposal = cycle.induce_relations(_observations("train"))[0]
    evaluation = cycle.evaluate_induced_relation(
        proposal, _observations("test", polarity=False)
    )
    assert evaluation.status is HypothesisStatus.CONTESTED
    with pytest.raises(ValueError, match="successful independent"):
        cycle.accept_induced_relation(
            proposal, evaluation=evaluation, assertion_id="a1",
            subject_concept_id="core", object_concept_id="memory",
            evidence_id="ev-memory",
        )
    assert len(memory.semantic) == 0


def test_insufficient_or_unverified_held_out_data_cannot_confirm_hypothesis():
    cycle, memory = _cycle()
    proposal = cycle.induce_relations(_observations("train"))[0]
    evaluation = cycle.evaluate_induced_relation(
        proposal, _observations("test", verified=False)
    )
    assert evaluation.status is HypothesisStatus.INSUFFICIENT_EVIDENCE
    with pytest.raises(ValueError):
        cycle.accept_induced_relation(
            proposal, evaluation=evaluation, assertion_id="a1",
            subject_concept_id="core", object_concept_id="memory",
            evidence_id="ev-memory",
        )
    assert len(memory.semantic) == 0


def test_training_observations_cannot_be_reused_as_held_out_evidence():
    cycle, _ = _cycle()
    training = _observations("train")
    proposal = cycle.induce_relations(training)[0]
    with pytest.raises(ValueError, match="disjoint"):
        cycle.evaluate_induced_relation(proposal, training)


def test_wrong_context_does_not_count_as_held_out_support():
    cycle, _ = _cycle()
    proposal = cycle.induce_relations(_observations("train"))[0]
    evaluation = cycle.evaluate_induced_relation(
        proposal, _observations("test", context="other-context")
    )
    assert evaluation.status is HypothesisStatus.INSUFFICIENT_EVIDENCE
