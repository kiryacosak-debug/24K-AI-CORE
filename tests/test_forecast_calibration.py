import pytest

from core24k.learning.forecast_calibration import ActionForecastCalibrator


def test_verified_observed_outcome_corrects_future_action_forecasts():
    calibrator = ActionForecastCalibrator()
    calibrator.register("plan-1", {"move": (0.8, 0.9), "wait": (-0.2, 0.8)})
    records = calibrator.observe(
        "plan-1", observed_actions=("move",), observed_value=0.1,
        verified=True, provenance="signed-execution-1",
    )
    assert len(records) == 1
    assert records[0].absolute_error == pytest.approx(0.7)
    utility, confidence = calibrator.correct("move", 0.8, 0.9)
    assert utility < 0.8
    assert confidence < 0.9
    assert calibrator.correct("wait", -0.2, 0.8) == (-0.2, 0.8)


def test_unverified_feedback_cannot_change_forecast_calibration():
    calibrator = ActionForecastCalibrator()
    calibrator.register("plan-2", {"move": (0.7, 0.8)})
    with pytest.raises(PermissionError, match="verified feedback"):
        calibrator.observe(
            "plan-2", observed_actions=("move",), observed_value=-0.5,
            verified=False, provenance=None,
        )
    assert calibrator.history() == ()
    assert calibrator.correct("move", 0.7, 0.8) == (0.7, 0.8)


def test_forecast_feedback_is_single_use_and_action_scoped():
    calibrator = ActionForecastCalibrator()
    calibrator.register("plan-3", {"move": (0.4, 0.7), "turn": (0.1, 0.6)})
    with pytest.raises(ValueError, match="present in the registered forecast"):
        calibrator.observe(
            "plan-3", observed_actions=("unknown",), observed_value=0.2,
            verified=True, provenance="signed-execution-3",
        )
    calibrator.observe(
        "plan-3", observed_actions=("move",), observed_value=0.2,
        verified=True, provenance="signed-execution-3",
    )
    with pytest.raises(KeyError, match="unknown forecast_id"):
        calibrator.observe(
            "plan-3", observed_actions=("move",), observed_value=0.2,
            verified=True, provenance="signed-execution-3",
        )
    assert len(calibrator.history("move")) == 1
    assert calibrator.history("turn") == ()


def test_verified_error_reason_changes_future_confidence_and_strategy_diagnosis():
    calibrator = ActionForecastCalibrator()
    for index in range(4):
        forecast_id = f"risk-{index}"
        calibrator.register(forecast_id, {"climb": (0.8, 0.95)})
        calibrator.observe(
            forecast_id, observed_actions=("climb",), observed_value=0.1,
            verified=True, provenance=f"signed-{index}",
            error_reason="risk_underestimated",
        )
    diagnosis = calibrator.diagnose("climb", minimum_samples=3)
    assert diagnosis.dominant_error_reason == "risk_underestimated"
    assert diagnosis.recommended_strategy_adjustment == "increase_risk_cost"
    _, corrected_confidence = calibrator.correct("climb", 0.8, 0.95)
    baseline = 0.95 * (1.0 - (4 / 7) * 0.7 / 2.0)
    assert corrected_confidence < baseline


def test_unknown_error_reason_is_rejected_without_consuming_forecast():
    calibrator = ActionForecastCalibrator()
    calibrator.register("bad-reason", {"move": (0.2, 0.8)})
    with pytest.raises(ValueError, match="error_reason"):
        calibrator.observe(
            "bad-reason", observed_actions=("move",), observed_value=0.1,
            verified=True, provenance="signed", error_reason="guess",
        )
    assert calibrator.has_pending("bad-reason")


def test_verified_failure_reasons_create_bounded_action_strategy_cost():
    calibrator = ActionForecastCalibrator()
    assert calibrator.strategy_cost("climb") == 0.0
    for index in range(4):
        forecast_id = f"risk-cost-{index}"
        calibrator.register(forecast_id, {"climb": (0.8, 0.9)})
        calibrator.observe(
            forecast_id, observed_actions=("climb",), observed_value=0.1,
            verified=True, provenance=f"signed-{index}",
            error_reason="risk_underestimated",
        )
    penalty = calibrator.strategy_cost("climb")
    assert 0.0 < penalty <= 0.35
