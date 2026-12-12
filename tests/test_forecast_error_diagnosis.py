from core24k.learning.forecast_calibration import ActionForecastCalibrator


def test_diagnosis_identifies_systematic_overestimation_and_recommends_correction():
    calibrator = ActionForecastCalibrator()
    for index in range(4):
        forecast_id = f"over-{index}"
        calibrator.register(forecast_id, {"launch": (0.9, 0.95)})
        calibrator.observe(
            forecast_id, observed_actions=("launch",), observed_value=0.1,
            verified=True, provenance=f"signed-{index}",
        )
    diagnosis = calibrator.diagnose("launch")
    assert diagnosis is not None
    assert diagnosis.calibration == "overestimated_and_overconfident"
    assert diagnosis.mean_bias > 0.7
    assert diagnosis.recommended_utility_shift < 0
    assert diagnosis.confidence_penalty > 0


def test_diagnosis_identifies_underestimation_without_overclaiming_small_samples():
    calibrator = ActionForecastCalibrator()
    calibrator.register("under-1", {"recover": (-0.8, 0.2)})
    calibrator.observe(
        "under-1", observed_actions=("recover",), observed_value=0.7,
        verified=True, provenance="signed-recovery",
    )
    assert calibrator.diagnose("recover") is None
    diagnosis = calibrator.diagnose("recover", minimum_samples=1)
    assert diagnosis.calibration == "underestimated_and_underconfident"
    assert diagnosis.recommended_utility_shift > 0


def test_unverified_feedback_never_enters_error_diagnosis():
    calibrator = ActionForecastCalibrator()
    calibrator.register("bad", {"deploy": (0.9, 0.9)})
    try:
        calibrator.observe(
            "bad", observed_actions=("deploy",), observed_value=-0.9,
            verified=False, provenance=None,
        )
    except PermissionError:
        pass
    assert calibrator.diagnose("deploy", minimum_samples=1) is None
