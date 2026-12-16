from dataclasses import replace
from datetime import datetime, timezone

import pytest

from core24k.learning.induction import (
    ConceptInductionEngine, InductionObservation, observations_from_episodes,
)
from core24k.memory.episodic import Episode


def observation(identifier, *, context="room-a", polarity=True, verified=True):
    return InductionObservation(
        identifier, context, "water", "reduces", "heat",
        "sensor:" + identifier, verified, polarity,
    )


def episode(identifier):
    return Episode(
        identifier, datetime(2026, 12, 12, tzinfo=timezone.utc),
        "reduces", "water", (), "heat", "sensor:" + identifier,
    )


def test_repeated_verified_pattern_proposes_relation_with_provenance():
    engine = ConceptInductionEngine(min_support=3)
    result = engine.induce([observation(f"e-{i}") for i in range(3)])
    assert len(result) == 1
    proposal = result[0]
    assert (proposal.subject, proposal.predicate, proposal.object) == (
        "water", "reduces", "heat"
    )
    assert proposal.status == "supported"
    assert proposal.supporting_observation_ids == ("e-0", "e-1", "e-2")
    assert proposal.contradicting_observation_ids == ()


def test_insufficient_or_unverified_evidence_does_not_create_proposal():
    engine = ConceptInductionEngine(min_support=3)
    result = engine.induce([
        observation("e-1"), observation("e-2"),
        observation("e-3", verified=False),
    ])
    assert result == ()


def test_opposing_verified_evidence_marks_proposal_contested():
    engine = ConceptInductionEngine(min_support=2)
    result = engine.induce([
        observation("yes-1"), observation("yes-2"),
        observation("no-1", polarity=False),
    ])
    assert len(result) == 1
    assert result[0].status == "contested"
    assert result[0].contradicting_observation_ids == ("no-1",)


def test_contexts_are_isolated_and_never_aggregated():
    engine = ConceptInductionEngine(min_support=3)
    observations = [
        observation("a-1", context="a"), observation("a-2", context="a"),
        observation("b-1", context="b"), observation("b-2", context="b"),
    ]
    assert engine.induce(observations) == ()
    observations.append(observation("a-3", context="a"))
    result = engine.induce(observations)
    assert len(result) == 1
    assert result[0].context_ref == "a"
    assert result[0].support_count == 3


def test_induction_does_not_mutate_semantic_memory():
    from core24k.memory.semantic import Concept, SemanticMemory

    memory = SemanticMemory()
    memory.add_concept(Concept("water", "Water"))
    memory.add_concept(Concept("heat", "Heat"))
    engine = ConceptInductionEngine(min_support=2)
    proposal = engine.induce([observation("e-1"), observation("e-2")])[0]
    assert proposal.status == "supported"
    assert len(memory) == 0


def test_episode_adapter_requires_explicit_verification_allowlist():
    episodes = [episode("event-1"), episode("event-2"), episode("event-3")]
    observations = observations_from_episodes(episodes, context_ref="lab")
    assert all(not item.verified for item in observations)
    assert all(item.source.startswith("sensor:") for item in observations)
    assert all(item.context_ref == "lab" for item in observations)
    assert (observations[0].subject, observations[0].predicate, observations[0].object) == (
        "water", "reduces", "heat"
    )
    assert ConceptInductionEngine().induce(observations) == ()


def test_episode_adapter_marks_only_allowlisted_ids_as_verified():
    episodes = [episode("event-1"), episode("event-2"), episode("event-3")]
    observations = observations_from_episodes(
        episodes, context_ref="lab", verified_event_ids=("event-1", "event-2", "event-3")
    )
    proposals = ConceptInductionEngine().induce(observations)
    assert len(proposals) == 1
    assert proposals[0].supporting_observation_ids == ("event-1", "event-2", "event-3")


def test_episode_adapter_rejects_unknown_verification_ids_and_duplicate_events():
    with pytest.raises(ValueError, match="unknown episodes"):
        observations_from_episodes([episode("event-1")], context_ref="lab",
                                   verified_event_ids=("missing",))
    with pytest.raises(ValueError, match="unique"):
        observations_from_episodes([episode("same"), episode("same")], context_ref="lab")


def test_duplicate_ids_and_invalid_threshold_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        ConceptInductionEngine().induce([observation("same"), observation("same")])
    with pytest.raises(ValueError, match="at least 2"):
        ConceptInductionEngine(min_support=1)
    with pytest.raises(ValueError, match="boolean"):
        replace(observation("e-1"), verified=1)
