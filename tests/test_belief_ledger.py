from datetime import datetime, timezone

import pytest

from core24k.cognition import BeliefLedger, BeliefStatus, Evidence, Proposition


NOW = datetime(2026, 12, 12, tzinfo=timezone.utc)
FACT = Proposition("system", "status", "operational")


def evidence(evidence_id, *, supports=True, confidence=0.8, source="sensor-A"):
    return Evidence(evidence_id, FACT, source, confidence, NOW, supports=supports)


def test_empty_ledger_reports_unknown_not_false_or_true():
    assessment = BeliefLedger().assess(FACT)
    assert assessment.status is BeliefStatus.UNKNOWN
    assert assessment.strongest_support == assessment.strongest_refutation == 0.0


def test_supporting_evidence_is_retained_with_provenance():
    ledger = BeliefLedger()
    item = evidence("e-1", source="camera-1")
    ledger.add(item)
    result = ledger.assess(FACT)
    assert result.status is BeliefStatus.SUPPORTED
    assert result.supporting_evidence == (item,)
    assert result.supporting_evidence[0].source == "camera-1"


def test_conflicting_evidence_is_preserved_as_contested():
    ledger = BeliefLedger()
    support = evidence("e-1", supports=True, confidence=0.95)
    refute = evidence("e-2", supports=False, confidence=0.70, source="sensor-B")
    ledger.extend([support, refute])
    result = ledger.assess(FACT)
    assert result.status is BeliefStatus.CONTESTED
    assert result.supporting_evidence == (support,)
    assert result.refuting_evidence == (refute,)
    assert result.strongest_support == 0.95
    assert result.strongest_refutation == 0.70


def test_refuting_evidence_does_not_get_discarded():
    ledger = BeliefLedger()
    item = evidence("e-3", supports=False)
    ledger.add(item)
    assert ledger.assess(FACT).status is BeliefStatus.REFUTED
    assert ledger.evidence_for(FACT) == (item,)


def test_duplicate_evidence_ids_are_rejected_without_partial_batch_write():
    ledger = BeliefLedger()
    ledger.add(evidence("existing"))
    with pytest.raises(ValueError):
        ledger.extend([evidence("new"), evidence("existing")])
    assert len(ledger) == 1
    with pytest.raises(ValueError):
        ledger.add(evidence("existing"))


@pytest.mark.parametrize("confidence", [-0.1, 1.1, float("nan"), float("inf"), True])
def test_confidence_must_be_finite_and_in_range(confidence):
    with pytest.raises(ValueError):
        evidence("bad", confidence=confidence)


def test_naive_timestamp_and_missing_provenance_are_rejected():
    with pytest.raises(ValueError):
        Evidence("naive", FACT, "sensor", 0.5, datetime(2026, 12, 12))
    with pytest.raises(ValueError):
        Evidence("", FACT, "sensor", 0.5, NOW)


def test_assessments_are_scoped_to_exact_proposition():
    ledger = BeliefLedger()
    ledger.add(evidence("e-1"))
    other = Proposition("system", "status", "offline")
    assert ledger.assess(other).status is BeliefStatus.UNKNOWN
