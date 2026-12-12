import pytest

from core24k.training.regression_diagnostics import (
    DiagnosticThresholds,
    RegressionDiagnosticInput,
    diagnose_regression,
)


def sample(**kwargs):
    values = {
        "previous_action_accuracy": {"observe": 0.9, "create": 0.7},
        "current_action_accuracy": {"observe": 0.7, "create": 0.7},
    }
    values.update(kwargs)
    return RegressionDiagnosticInput(**values)


def test_identifies_low_data_as_a_hypothesis():
    result = diagnose_regression(sample(new_examples_by_action={"observe": 1, "create": 8}))
    assert result.findings[0].cause == "data_scarcity"
    assert result.findings[0].confidence == "medium"
    assert result.findings[0].affected_actions == ("observe",)


def test_identifies_insufficient_replay_for_regressed_action():
    result = diagnose_regression(sample(replay_examples_by_action={"observe": 0, "create": 4}))
    assert result.findings[0].cause == "catastrophic_forgetting"


def test_identifies_overfitting_only_with_train_and_validation_evidence():
    result = diagnose_regression(sample(
        training_accuracy_delta=0.12, validation_accuracy_delta=-0.08,
    ))
    assert result.findings[0].cause == "overfitting"


def test_training_and_validation_loss_trend_can_flag_overfitting():
    result = diagnose_regression(sample(
        training_loss_delta=-0.12, validation_loss_delta=0.09,
    ))
    finding = next(item for item in result.findings if item.cause == "overfitting")
    assert finding.confidence == "medium"
    assert "Training loss changed" in finding.evidence[0]


def test_interference_is_low_confidence_and_requires_mixed_action_outcomes():
    result = diagnose_regression(sample(
        current_action_accuracy={"observe": 0.7, "create": 0.9},
    ))
    finding = next(item for item in result.findings if item.cause == "knowledge_interference")
    assert finding.confidence == "low"
    assert finding.affected_actions == ("create", "observe")


def test_missing_telemetry_does_not_invent_a_cause():
    result = diagnose_regression(sample())
    assert [item.cause for item in result.findings] == ["unclassified"]
    assert any("counts were not supplied" in item for item in result.limitations)


def test_no_regression_returns_no_findings():
    result = diagnose_regression(sample(
        current_action_accuracy={"observe": 0.88, "create": 0.72},
    ))
    assert result.status == "no_material_regression"
    assert result.findings == ()


def test_output_order_is_deterministic():
    first = diagnose_regression(sample(
        current_action_accuracy={"create": 0.9, "observe": 0.7},
        new_examples_by_action={"observe": 0, "create": 2},
        replay_examples_by_action={"observe": 0, "create": 0},
    ))
    second = diagnose_regression(sample(
        current_action_accuracy={"observe": 0.7, "create": 0.9},
        new_examples_by_action={"create": 2, "observe": 0},
        replay_examples_by_action={"create": 0, "observe": 0},
    ))
    assert first == second


def test_rejects_invalid_scores_counts_and_thresholds():
    with pytest.raises(ValueError, match="between zero and one"):
        diagnose_regression(sample(current_action_accuracy={"observe": 1.2, "create": 0.7}))
    with pytest.raises(ValueError, match="non-negative integers"):
        diagnose_regression(sample(new_examples_by_action={"observe": -1}))
    with pytest.raises(ValueError, match="finite and non-negative"):
        DiagnosticThresholds(regression_delta=float("nan"))


def test_rejects_action_coverage_mismatch():
    with pytest.raises(ValueError, match="coverage must match"):
        diagnose_regression(sample(current_action_accuracy={"observe": 0.7}))
