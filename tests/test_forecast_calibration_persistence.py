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


def test_recent_strategy_regression_is_detected_and_penalized(tmp_path):
    store = SQLiteActionForecastStore(tmp_path / "strategy-drift.sqlite3")
    context = make_context("tenant-drift")
    calibrator = ActionForecastCalibrator(store=store, context=context)
    for index in range(4):
        calibrator.observe_alternative_outcomes(
            f"good-{index}", observed_values={"candidate": 0.9, "alternative": -0.5},
            verified=True, provenance=f"signed-good-{index}",
        )
    for index in range(4):
        calibrator.observe_alternative_outcomes(
            f"bad-{index}", observed_values={"candidate": -0.9, "alternative": 0.6},
            verified=True, provenance=f"signed-bad-{index}",
        )
    restored = ActionForecastCalibrator(store=store, context=context)
    drift = restored.strategy_drift("candidate", recent_window=4, minimum_comparisons=3)
    assert drift.detected is True
    assert drift.prior_preference > drift.recent_preference
    assert restored.strategy_cost("candidate") > restored.strategy_cost("alternative")


def test_strategy_drift_requires_enough_recent_and_prior_evidence():
    calibrator = ActionForecastCalibrator()
    for index in range(3):
        calibrator.observe_alternative_outcomes(
            f"only-{index}", observed_values={"a": -0.5, "b": 0.5},
            verified=True, provenance=f"signed-{index}",
        )
    drift = calibrator.strategy_drift("a", recent_window=2, minimum_comparisons=2)
    assert drift.detected is False
    assert drift.prior_comparisons == 1
    assert drift.recent_comparisons == 2


def test_recent_verified_results_recommend_switch_and_rollback_candidate():
    calibrator = ActionForecastCalibrator()
    for index in range(4):
        calibrator.observe_alternative_outcomes(
            f"recent-{index}", observed_values={"old": -0.8, "new": 0.8},
            verified=True, provenance=f"signed-{index}",
        )
    decision = calibrator.recommend_strategy_switch(
        "old", ["old", "new"], recent_window=4, minimum_comparisons=3,
    )
    assert decision.should_switch is True
    assert decision.recommended_action == "new"
    assert decision.reason == "recent_verified_outcomes_favor_alternative"


def test_strategy_switch_refuses_to_overreact_to_insufficient_evidence():
    calibrator = ActionForecastCalibrator()
    calibrator.observe_alternative_outcomes(
        "single", observed_values={"old": -0.8, "new": 0.8},
        verified=True, provenance="signed-one",
    )
    decision = calibrator.recommend_strategy_switch(
        "old", ["old", "new"], recent_window=1, minimum_comparisons=3,
    )
    assert decision.should_switch is False
    assert decision.recommended_action == "old"
    assert decision.reason == "insufficient_recent_verified_evidence"

def test_strategy_switch_rolls_back_after_verified_regression_and_survives_restart(tmp_path):
    store = SQLiteActionForecastStore(tmp_path / "switch.sqlite3")
    context = make_context("tenant-switch")
    first = ActionForecastCalibrator(store=store, context=context)
    assert first.begin_strategy_switch(
        "switch-1", previous_action="steady", selected_action="fast",
        baseline_value=0.6, verified_evidence_count=4,
    ) == "fast"
    result = first.observe_strategy_switch(
        "switch-1", observed_value=0.2, verified=True,
        provenance="signed-post-switch-run",
    )
    assert result.rolled_back is True
    assert result.active_action == "steady"
    restored = ActionForecastCalibrator(store=store, context=context)
    assert restored.active_strategy("switch-1") == "steady"


def test_strategy_switch_confirms_when_verified_result_holds_baseline(tmp_path):
    store = SQLiteActionForecastStore(tmp_path / "switch-confirm.sqlite3")
    context = make_context("tenant-switch-confirm")
    calibrator = ActionForecastCalibrator(store=store, context=context)
    calibrator.begin_strategy_switch(
        "switch-2", previous_action="steady", selected_action="fast",
        baseline_value=0.4, verified_evidence_count=3,
    )
    result = calibrator.observe_strategy_switch(
        "switch-2", observed_value=0.5, verified=True,
        provenance="signed-confirmation",
    )
    assert result.rolled_back is False
    assert result.active_action == "fast"


def test_strategy_switch_cannot_be_resolved_from_unverified_feedback(tmp_path):
    store = SQLiteActionForecastStore(tmp_path / "switch-unverified.sqlite3")
    context = make_context("tenant-switch-unverified")
    calibrator = ActionForecastCalibrator(store=store, context=context)
    calibrator.begin_strategy_switch(
        "switch-3", previous_action="steady", selected_action="fast",
        baseline_value=0.4, verified_evidence_count=2,
    )
    with pytest.raises(PermissionError):
        calibrator.observe_strategy_switch(
            "switch-3", observed_value=-0.5, verified=False,
            provenance="unsigned",
        )


def test_exploration_selects_safe_alternative_with_sufficient_evidence():
    decision = ActionForecastCalibrator().choose_exploration_action(
        "steady", candidate_values={"steady": 0.55, "alternative": 0.52, "risky": 0.9},
        uncertainty={"steady": 0.1, "alternative": 0.9, "risky": 0.1},
        risk_costs={"steady": 0.05, "alternative": 0.05, "risky": 0.8},
        verified_counts={"steady": 16, "alternative": 2, "risky": 20},
        exploration_weight=0.3, max_risk_cost=0.2, minimum_evidence=2,
    )
    assert decision.selected_action == "alternative"
    assert decision.explored_alternative is True
    assert "risky" not in decision.scores


def test_exploration_retains_current_action_without_minimum_evidence():
    decision = ActionForecastCalibrator().choose_exploration_action(
        "steady", candidate_values={"steady": 0.5, "new": 0.9},
        uncertainty={"steady": 0.0, "new": 1.0}, risk_costs={"steady": 0.0, "new": 0.0},
        verified_counts={"steady": 8, "new": 1}, exploration_weight=0.5, minimum_evidence=2,
    )
    assert decision.selected_action == "steady"
    assert decision.explored_alternative is False


def test_exploration_rejects_current_strategy_above_risk_limit():
    with pytest.raises(ValueError, match="current strategy exceeds"):
        ActionForecastCalibrator().choose_exploration_action(
            "steady", candidate_values={"steady": 0.5, "safe": 0.4},
            uncertainty={"steady": 0.0, "safe": 0.1}, risk_costs={"steady": 0.9, "safe": 0.1},
            verified_counts={"steady": 5, "safe": 5}, max_risk_cost=0.2,
        )
