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
