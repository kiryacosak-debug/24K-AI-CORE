import pytest

from core24k.training.longitudinal import compare_benchmark_metrics


BASE = {"action_accuracy": 0.8, "value_mae": 0.2, "value_rmse": 0.3}
HASH = "a" * 64


def test_changed_benchmark_is_not_comparable():
    result = compare_benchmark_metrics(
        BASE, {"action_accuracy": 0.9, "value_mae": 0.1, "value_rmse": 0.2},
        previous_benchmark_sha256=HASH, current_benchmark_sha256="b" * 64,
    )
    assert result.comparable is False
    assert result.status == "incomparable"
    assert result.action_accuracy_delta is None


def test_detects_regression_and_recommends_review_not_auto_activation():
    result = compare_benchmark_metrics(
        BASE, {"action_accuracy": 0.7, "value_mae": 0.3, "value_rmse": 0.4},
        previous_benchmark_sha256=HASH, current_benchmark_sha256=HASH,
    )
    assert result.comparable is True
    assert result.status == "regression"
    assert "never automatic" in result.recommendation


def test_detects_improvement_and_stability():
    improved = compare_benchmark_metrics(
        BASE, {"action_accuracy": 0.9, "value_mae": 0.1, "value_rmse": 0.2},
        previous_benchmark_sha256=HASH, current_benchmark_sha256=HASH,
    )
    stable = compare_benchmark_metrics(
        BASE, BASE, previous_benchmark_sha256=HASH, current_benchmark_sha256=HASH,
    )
    assert improved.status == "improved"
    assert stable.status == "stable"


def test_rejects_nonfinite_metrics_and_invalid_hashes():
    with pytest.raises(ValueError, match="finite"):
        compare_benchmark_metrics(
            BASE, {**BASE, "value_mae": float("nan")},
            previous_benchmark_sha256=HASH, current_benchmark_sha256=HASH,
        )
    with pytest.raises(ValueError, match="SHA-256"):
        compare_benchmark_metrics(
            BASE, BASE, previous_benchmark_sha256="bad", current_benchmark_sha256=HASH,
        )


def test_tolerance_prevents_tiny_noise_from_becoming_regression():
    result = compare_benchmark_metrics(
        BASE, {"action_accuracy": 0.799, "value_mae": 0.201, "value_rmse": 0.301},
        previous_benchmark_sha256=HASH, current_benchmark_sha256=HASH,
        accuracy_tolerance=0.002, error_tolerance=0.002,
    )
    assert result.status == "stable"


def test_detects_forgetting_in_one_action_even_when_aggregate_is_flat():
    old = {**BASE, "per_action_accuracy": [
        {"action": "observe", "accuracy": 0.9, "count": 10},
        {"action": "create", "accuracy": 0.7, "count": 10},
    ]}
    new = {**BASE, "per_action_accuracy": [
        {"action": "observe", "accuracy": 0.6, "count": 10},
        {"action": "create", "accuracy": 1.0, "count": 10},
    ]}
    result = compare_benchmark_metrics(
        old, new, previous_benchmark_sha256=HASH, current_benchmark_sha256=HASH,
    )
    assert result.status == "regression"
    assert result.forgotten_actions == ("observe",)
    assert ("observe", -0.30000000000000004) in result.per_action_accuracy_deltas


def test_rejects_changed_action_coverage_for_same_benchmark():
    old = {**BASE, "per_action_accuracy": [{"action": "observe", "accuracy": 0.8, "count": 10}]}
    new = {**BASE, "per_action_accuracy": [{"action": "create", "accuracy": 0.8, "count": 10}]}
    with pytest.raises(ValueError, match="coverage changed"):
        compare_benchmark_metrics(
            old, new, previous_benchmark_sha256=HASH, current_benchmark_sha256=HASH,
        )


def test_rejects_nonfinite_tolerances_and_out_of_range_accuracy():
    with pytest.raises(ValueError, match="finite and non-negative"):
        compare_benchmark_metrics(
            BASE, BASE, previous_benchmark_sha256=HASH, current_benchmark_sha256=HASH,
            accuracy_tolerance=float("nan"),
        )
    with pytest.raises(ValueError, match="between zero and one"):
        compare_benchmark_metrics(
            BASE, {**BASE, "action_accuracy": 1.2},
            previous_benchmark_sha256=HASH, current_benchmark_sha256=HASH,
        )
