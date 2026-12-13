import pytest
from core24k.auth.session import PrincipalContext, TenantScope
from core24k.learning.forecast_calibration import (
    ActionForecastCalibrator, SQLiteActionForecastStore,
)
from core24k.profiles.access import ProfilePrincipal


def make_context(tenant_id):
    return PrincipalContext(
        principal=ProfilePrincipal(tenant_id), tenant=TenantScope(tenant_id),
        issuer="https://issuer.example", audience="24k-tests",
        expires_at=2_000_000_000,
    )


def test_pending_forecast_and_verified_calibration_survive_restart(tmp_path):
    store = SQLiteActionForecastStore(tmp_path / "forecast.sqlite3")
    context = make_context("tenant-a")
    first = ActionForecastCalibrator(store=store, context=context)
    first.register("plan-1", {"move": (0.8, 0.9), "wait": (-0.2, 0.8)})

    restarted_before_observation = ActionForecastCalibrator(store=store, context=context)
    assert restarted_before_observation.has_pending("plan-1")
    records = restarted_before_observation.observe(
        "plan-1", observed_actions=("move",), observed_value=0.1,
        verified=True, provenance="signed-execution-1",
    )
    assert len(records) == 1

    restarted_after_observation = ActionForecastCalibrator(store=store, context=context)
    assert restarted_after_observation.history("move") == records
    utility, confidence = restarted_after_observation.correct("move", 0.8, 0.9)
    assert utility < 0.8
    assert confidence < 0.9
    assert restarted_after_observation.correct("wait", -0.2, 0.8) == (-0.2, 0.8)
    assert not restarted_after_observation.has_pending("plan-1")


def test_forecast_store_is_tenant_isolated(tmp_path):
    store = SQLiteActionForecastStore(tmp_path / "forecast-tenants.sqlite3")
    tenant_a, tenant_b = make_context("tenant-a"), make_context("tenant-b")
    calibrator_a = ActionForecastCalibrator(store=store, context=tenant_a)
    calibrator_a.register("same-plan-id", {"move": (0.7, 0.8)})
    calibrator_a.observe(
        "same-plan-id", observed_actions=("move",), observed_value=-0.2,
        verified=True, provenance="signed-a",
    )

    calibrator_b = ActionForecastCalibrator(store=store, context=tenant_b)
    assert calibrator_b.history() == ()
    assert not calibrator_b.has_pending("same-plan-id")
    assert calibrator_b.correct("move", 0.7, 0.8) == (0.7, 0.8)


def test_forecast_state_is_not_persisted_without_authenticated_context(tmp_path):
    store = SQLiteActionForecastStore(tmp_path / "forecast-auth.sqlite3")
    try:
        ActionForecastCalibrator(store=store)
    except ValueError as exc:
        assert "authenticated context" in str(exc)
    else:
        raise AssertionError("store must require authenticated tenant context")


def test_verified_error_reason_survives_restart_and_guides_strategy(tmp_path):
    store = SQLiteActionForecastStore(tmp_path / "forecast-reasons.sqlite3")
    context = make_context("tenant-reasons")
    first = ActionForecastCalibrator(store=store, context=context)
    first.register("risk-plan", {"climb": (0.9, 0.95)})
    first.observe(
        "risk-plan", observed_actions=("climb",), observed_value=0.0,
        verified=True, provenance="signed-risk-trace",
        error_reason="risk_underestimated",
    )
    restored = ActionForecastCalibrator(store=store, context=context)
    assert restored.history("climb")[0].error_reason == "risk_underestimated"
    assert restored.diagnose("climb", minimum_samples=1).recommended_strategy_adjustment == "increase_risk_cost"


def test_pairwise_strategy_comparisons_persist_and_change_action_cost(tmp_path):
    store = SQLiteActionForecastStore(tmp_path / "pairwise.sqlite3")
    context = make_context("tenant-pairwise")
    calibrator = ActionForecastCalibrator(store=store, context=context)
    calibrator.observe_alternative_outcomes(
        "comparison-1", observed_values={"slow": -0.8, "safe": 0.8},
        verified=True, provenance="signed-intervention-1",
    )
    calibrator.observe_alternative_outcomes(
        "comparison-2", observed_values={"slow": -0.5, "safe": 0.6},
        verified=True, provenance="signed-intervention-2",
    )
    restored = ActionForecastCalibrator(store=store, context=context)
    preference, count = restored.pairwise_preference("safe")
    assert count == 2
    assert preference > 0.5
    assert restored.strategy_cost("slow") > restored.strategy_cost("safe")


def test_pairwise_strategy_learning_rejects_unverified_or_duplicate_feedback():
    calibrator = ActionForecastCalibrator()
    with pytest.raises(PermissionError):
        calibrator.observe_alternative_outcomes(
            "bad", observed_values={"a": 0.2, "b": 0.4},
            verified=False, provenance="unsigned",
        )
    calibrator.observe_alternative_outcomes(
        "good", observed_values={"a": 0.2, "b": 0.4},
        verified=True, provenance="signed",
    )
    with pytest.raises(ValueError, match="duplicate"):
        calibrator.observe_alternative_outcomes(
            "good", observed_values={"a": 0.8, "b": 0.1},
            verified=True, provenance="signed",
        )
