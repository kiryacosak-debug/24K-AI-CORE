from datetime import datetime, timezone

import pytest

from core24k.cognition.beliefs import BeliefLedger, Evidence, Proposition
from core24k.cognition.decision import DecisionCandidate, DecisionEngine

NOW = datetime(2026, 12, 12, 10, tzinfo=timezone.utc)


def claim(name: str) -> Proposition:
    return Proposition("system", "supports", name)


def add(ledger: BeliefLedger, proposition: Proposition, evidence_id: str, *, supports=True, confidence=0.9):
    ledger.add(Evidence(evidence_id, proposition, "benchmark", confidence, NOW, supports, "test"))


def candidate(candidate_id, proposition, utility, *, constraints=(), risk=0.0):
    return DecisionCandidate(candidate_id, candidate_id, utility, (proposition,), constraints, risk)


def test_selects_higher_scoring_supported_candidate_with_audit_trail():
    ledger = BeliefLedger()
    fast = claim("fast_path")
    safe = claim("safe_path")
    add(ledger, fast, "ev-fast", confidence=0.8)
    add(ledger, safe, "ev-safe", confidence=0.95)
    result = DecisionEngine().decide(
        [candidate("fast", fast, 0.4), candidate("safe", safe, 0.8)],
        beliefs=ledger,
    )
    assert result.selected_candidate_id == "safe"
    assert result.status == "selected"
    audit = next(item for item in result.candidates if item.candidate_id == "safe")
    assert audit.evidence[0].supporting_evidence_ids == ("ev-safe",)


def test_abstains_when_evidence_is_unknown_or_contested():
    ledger = BeliefLedger()
    unknown = claim("unknown")
    contested = claim("contested")
    add(ledger, contested, "yes", supports=True)
    add(ledger, contested, "no", supports=False)
    result = DecisionEngine().decide(
        [candidate("unknown", unknown, 10), candidate("contested", contested, 10)],
        beliefs=ledger,
    )
    assert result.abstained
    assert result.reason == "no_candidate_satisfies_evidence_and_constraints"


def test_hard_constraint_unknown_or_refuted_vetoes_candidate():
    ledger = BeliefLedger()
    support = claim("evidence")
    required = claim("must_be_safe")
    add(ledger, support, "e1")
    add(ledger, required, "e2", supports=False)
    result = DecisionEngine().decide(
        [candidate("unsafe", support, 100, constraints=(required,))],
        beliefs=ledger,
    )
    assert result.abstained
    assert result.candidates[0].veto_reasons[0].startswith("hard_constraint_refuted")


def test_abstains_when_two_options_are_too_close():
    ledger = BeliefLedger()
    p1, p2 = claim("one"), claim("two")
    add(ledger, p1, "e1")
    add(ledger, p2, "e2")
    result = DecisionEngine(minimum_margin=0.1).decide(
        [candidate("a", p1, 0.5), candidate("b", p2, 0.52)],
        beliefs=ledger,
    )
    assert result.abstained
    assert result.reason == "candidate_scores_too_close"


def test_risk_penalty_can_change_the_selected_option():
    ledger = BeliefLedger()
    p1, p2 = claim("one"), claim("two")
    add(ledger, p1, "e1")
    add(ledger, p2, "e2")
    result = DecisionEngine().decide(
        [candidate("high-upside", p1, 1.0, risk=0.8), candidate("balanced", p2, 0.6)],
        beliefs=ledger,
    )
    assert result.selected_candidate_id == "balanced"


def test_rejects_candidates_without_explicit_evidence():
    with pytest.raises(ValueError, match="non-empty tuple"):
        DecisionCandidate("empty", "empty", 1.0, ())


def test_rejects_non_finite_scores():
    with pytest.raises(ValueError, match="finite"):
        candidate("bad", claim("x"), float("nan"))
