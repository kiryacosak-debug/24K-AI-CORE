from types import SimpleNamespace

from core24k.evaluation.revision_gate import (
    CandidateStatus,
    RevisionGatePolicy,
    evaluate_revision_candidate,
)


def comparison(exact, token, *, task_exact=None, task_token=None):
    return {
        "split": "test",
        "cases_compared": 10,
        "delta": {"exact_match_rate": exact, "mean_token_accuracy": token},
        "by_task_delta": {
            "reasoning": {
                "exact_match_rate_delta": exact if task_exact is None else task_exact,
                "mean_token_accuracy_delta": token if task_token is None else task_token,
            }
        },
    }


def experiment(correction, retention):
    return SimpleNamespace(
        benchmark_comparison=correction,
        retention_comparison=retention,
    )


def test_candidate_eligible_when_correction_improves_and_retention_holds():
    result = evaluate_revision_candidate(experiment(
        comparison(0.1, 0.08),
        comparison(0.0, -0.01),
    ))
    assert result.status is CandidateStatus.ELIGIBLE
    assert result.correction_exact_match_delta == 0.1
    assert result.retention_token_accuracy_delta == -0.01


def test_candidate_rejected_when_retention_regresses_too_far():
    result = evaluate_revision_candidate(experiment(
        comparison(0.2, 0.15),
        comparison(-0.08, -0.01),
    ))
    assert result.status is CandidateStatus.REJECTED
    assert any("Retention exact-match" in reason for reason in result.reasons)


def test_candidate_rejected_when_any_task_has_large_regression():
    result = evaluate_revision_candidate(experiment(
        comparison(0.2, 0.15, task_exact=-0.12),
        comparison(0.0, 0.0),
    ))
    assert result.status is CandidateStatus.REJECTED
    assert any("task 'reasoning'" in reason for reason in result.reasons)


def test_candidate_requires_separate_retention_test():
    result = evaluate_revision_candidate(experiment(comparison(0.3, 0.2), None))
    assert result.status is CandidateStatus.INSUFFICIENT_EVIDENCE


def test_candidate_requires_heldout_test_split_and_valid_metrics():
    invalid = comparison(0.3, 0.2)
    invalid["split"] = "validation"
    result = evaluate_revision_candidate(experiment(invalid, comparison(0.0, 0.0)))
    assert result.status is CandidateStatus.INSUFFICIENT_EVIDENCE


def test_candidate_rejected_if_correction_did_not_improve():
    result = evaluate_revision_candidate(experiment(
        comparison(0.0, -0.01),
        comparison(0.0, 0.0),
    ))
    assert result.status is CandidateStatus.REJECTED


def test_policy_rejects_negative_or_non_finite_thresholds():
    import pytest
    with pytest.raises(ValueError):
        RevisionGatePolicy(maximum_retention_exact_match_regression=-0.1)
    with pytest.raises(ValueError):
        RevisionGatePolicy(maximum_retention_token_accuracy_regression=float("nan"))
