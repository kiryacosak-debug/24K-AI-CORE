from datetime import datetime, timedelta, timezone

import pytest

from core24k.cognition.beliefs import Evidence, Proposition
from core24k.cognition.revision import (
    ReasoningErrorKind,
    ReasoningRevisionLedger,
    RevisionStatus,
)
from core24k.cognition.revision_evaluation import RevisionProposalEvaluator
from core24k.learning.feedback import LearningLedger, Prediction, PredictionOutcome

NOW = datetime(2026, 12, 12, 10, tzinfo=timezone.utc)


def make_learning(*, verified=True, observed="wrong", context="context-A"):
    ledger = LearningLedger()
    ledger.record_prediction(Prediction(
        "prediction-1", "planner-v2", "expected", NOW - timedelta(minutes=2), context
    ))
    ledger.record_outcome(PredictionOutcome(
        "outcome-1", "prediction-1", observed, NOW - timedelta(minutes=1),
        "evaluation-harness", verified, "signed-run-42" if verified else None,
    ))
    return ledger


def propose(ledger, *, revisions=None, **overrides):
    args = dict(
        proposal_id="revision-1",
        prediction_id="prediction-1",
        error_kind=ReasoningErrorKind.REASONING,
        diagnosis="The planner applied a rule outside its valid preconditions.",
        revised_conclusion="Use rule R only when precondition P is established.",
        supporting_evidence_ids=("outcome-1",),
        created_at=NOW,
    )
    args.update(overrides)
    target = revisions if revisions is not None else ReasoningRevisionLedger()
    return target.propose(ledger, **args)



def ready_evaluation(proposal, learning, evaluation_id="evaluation-1"):
    evidence = (
        Evidence("source-A", Proposition("A", "supports", "B"), "source-A", 0.9, NOW),
        Evidence("source-B", Proposition("C", "supports", "D"), "source-B", 0.9, NOW),
    )
    return RevisionProposalEvaluator().evaluate(
        proposal, learning, evidence,
        evaluation_id=evaluation_id, evaluated_at=NOW,
    )


def test_verified_mismatch_creates_a_context_bound_auditable_proposal():
    learning = make_learning()
    revisions = ReasoningRevisionLedger()
    proposal = revisions.propose(
        learning,
        proposal_id="revision-1",
        prediction_id="prediction-1",
        error_kind=ReasoningErrorKind.REASONING,
        diagnosis="A rule was applied without its precondition.",
        revised_conclusion="Require precondition P before applying rule R.",
        supporting_evidence_ids=("outcome-1",),
        created_at=NOW,
    )
    assert proposal.prior_conclusion == "expected"
    assert proposal.observed_outcome == "wrong"
    assert proposal.context_ref == "context-A"
    assert proposal.strategy_id == "planner-v2"
    assert proposal.status is RevisionStatus.PROPOSED
    assert revisions.status("revision-1") is RevisionStatus.PROPOSED


def test_match_and_unverified_outcome_cannot_create_revision():
    for learning in (make_learning(observed="expected"), make_learning(verified=False)):
        with pytest.raises(ValueError, match="verified prediction mismatch"):
            propose(learning)


def test_contested_proposal_cannot_be_accepted_but_can_be_rejected():
    revisions = ReasoningRevisionLedger()
    proposal = revisions.propose(
        make_learning(),
        proposal_id="revision-1",
        prediction_id="prediction-1",
        error_kind=ReasoningErrorKind.AMBIGUOUS_EVIDENCE,
        diagnosis="Evidence is mixed.",
        revised_conclusion="Defer this conclusion pending another observation.",
        supporting_evidence_ids=("outcome-1", "source-A"),
        contradicting_evidence_ids=("source-B",),
        created_at=NOW,
    )
    assert proposal.status is RevisionStatus.CONTESTED
    with pytest.raises(ValueError, match="contested"):
        revisions.decide(
            "revision-1", decision_id="decision-1", accept=True,
            rationale="Attempted acceptance", decided_at=NOW,
        )
    decision = revisions.decide(
        "revision-1", decision_id="decision-2", accept=False,
        rationale="Conflicting evidence must be resolved first.", decided_at=NOW,
    )
    assert decision.status is RevisionStatus.REJECTED
    assert revisions.status("revision-1") is RevisionStatus.REJECTED


def test_acceptance_is_explicit_and_does_not_change_learning_history():
    learning = make_learning()
    revisions = ReasoningRevisionLedger()
    proposal = propose(
        learning, revisions=revisions,
        supporting_evidence_ids=("outcome-1", "source-A", "source-B"),
    )
    before = learning.assess("prediction-1")
    evaluation = ready_evaluation(proposal, learning)
    decision = revisions.decide(
        proposal.proposal_id, decision_id="decision-1", accept=True,
        rationale="Independent review confirmed the diagnosis.", decided_at=NOW,
        evaluation=evaluation,
    )
    assert decision.status is RevisionStatus.ACCEPTED
    assert revisions.status(proposal.proposal_id) is RevisionStatus.ACCEPTED
    assert learning.assess("prediction-1") == before
    assert len(learning.predictions()) == 1


def test_proposal_requires_verified_outcome_reference_and_unique_ids():
    learning = make_learning()
    with pytest.raises(ValueError, match="include the verified outcome ID"):
        propose(learning, supporting_evidence_ids=("other-evidence",))
    revisions = ReasoningRevisionLedger()
    proposal = revisions.propose(
        learning, proposal_id="revision-1", prediction_id="prediction-1",
        error_kind=ReasoningErrorKind.EXECUTION, diagnosis="Execution failed.",
        revised_conclusion="Retry only after resource availability is confirmed.",
        supporting_evidence_ids=("outcome-1", "source-A", "source-B"), created_at=NOW,
    )
    with pytest.raises(ValueError, match="duplicate proposal_id"):
        revisions.propose(
            learning, proposal_id="revision-1", prediction_id="prediction-1",
            error_kind=ReasoningErrorKind.EXECUTION, diagnosis="Duplicate.",
            revised_conclusion="Another candidate.", supporting_evidence_ids=("outcome-1",),
            created_at=NOW,
        )
    evaluation = ready_evaluation(proposal, learning, "evaluation-3")
    revisions.decide(
        proposal.proposal_id, decision_id="decision-1", accept=True,
        rationale="Accepted after independent evidence review.",
        decided_at=NOW, evaluation=evaluation,
    )
    with pytest.raises(ValueError, match="one final decision"):
        revisions.decide(
            proposal.proposal_id, decision_id="decision-2", accept=False,
            rationale="Conflicting decision.", decided_at=NOW,
            evaluation=evaluation,
        )


def test_decisions_are_append_only_and_time_ordered():
    revisions = ReasoningRevisionLedger()
    proposal = propose(make_learning(), revisions=revisions)
    with pytest.raises(ValueError, match="cannot precede"):
        revisions.decide(
            proposal.proposal_id, decision_id="decision-1", accept=False,
            rationale="Too early.", decided_at=NOW - timedelta(seconds=1),
        )
    revisions.decide(
        proposal.proposal_id, decision_id="decision-1", accept=False,
        rationale="Reviewed and rejected.", decided_at=NOW,
    )
    assert len(revisions.proposals()) == 1
    assert len(revisions.decisions()) == 1
