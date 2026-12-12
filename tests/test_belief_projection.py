from datetime import datetime, timezone

import pytest

from core24k.cognition import (
    BeliefLedger, BeliefStatus, Evidence, Proposition, project_supported_beliefs,
    proposition_fact,
)


NOW = datetime(2026, 12, 12, tzinfo=timezone.utc)


def add(ledger, proposition, evidence_id, supports=True, confidence=0.8):
    ledger.add(Evidence(evidence_id, proposition, "test-source", confidence, NOW, supports))


def test_only_supported_beliefs_become_planner_facts():
    known = Proposition("door", "state", "open")
    contested = Proposition("door", "state", "locked")
    unknown = Proposition("room", "occupancy", "empty")
    refuted = Proposition("alarm", "state", "active")
    ledger = BeliefLedger()
    add(ledger, known, "k1")
    add(ledger, contested, "c1", True)
    add(ledger, contested, "c2", False)
    add(ledger, refuted, "r1", False)

    result = project_supported_beliefs(ledger, [known, contested, unknown, refuted])
    assert result.included == (known,)
    assert result.state.facts == frozenset({proposition_fact(known)})
    assert [item[1] for item in result.excluded] == [
        BeliefStatus.CONTESTED, BeliefStatus.UNKNOWN, BeliefStatus.REFUTED,
    ]


def test_minimum_confidence_excludes_weak_support():
    fact = Proposition("sensor", "reading", "nominal")
    ledger = BeliefLedger()
    add(ledger, fact, "weak", confidence=0.35)
    result = project_supported_beliefs(ledger, [fact], minimum_confidence=0.7)
    assert result.state.facts == frozenset()
    assert result.excluded[0][2] == "below_minimum_confidence"


def test_fact_encoding_is_unambiguous_for_delimiter_characters():
    left = Proposition("a::b", "c", "d")
    right = Proposition("a", "b::c", "d")
    assert proposition_fact(left) != proposition_fact(right)


@pytest.mark.parametrize("threshold", [-0.1, 1.1, True])
def test_invalid_confidence_threshold_is_rejected(threshold):
    with pytest.raises(ValueError):
        project_supported_beliefs(BeliefLedger(), [], minimum_confidence=threshold)
