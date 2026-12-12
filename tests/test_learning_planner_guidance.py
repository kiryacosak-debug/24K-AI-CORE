from datetime import datetime, timedelta, timezone

import pytest

from core24k.cognition import ActionOperator, SymbolicPlanner, WorldState
from core24k.learning import LearningLedger, Prediction, PredictionOutcome
from core24k.learning.planner_guidance import LearningGuidedPlanner

NOW = datetime(2026, 12, 12, 10, tzinfo=timezone.utc)


def add_history(ledger, strategy, prefix, expected, observed):
    for index in range(4):
        prediction_id = f"{prefix}-p{index}"
        ledger.record_prediction(Prediction(
            prediction_id, strategy, expected, NOW + timedelta(seconds=index)
        ))
        ledger.record_outcome(PredictionOutcome(
            f"{prefix}-o{index}", prediction_id, observed,
            NOW + timedelta(minutes=1, seconds=index), "verified-evaluator",
            True, f"evaluation:{prefix}:{index}",
        ))


def forked_actions():
    return [
        ActionOperator("a_unproven", frozenset({"start"}), frozenset({"bad_route"})),
        ActionOperator("z_reliable", frozenset({"start"}), frozenset({"good_route"})),
        ActionOperator("finish_bad", frozenset({"bad_route"}), frozenset({"goal"})),
        ActionOperator("finish_good", frozenset({"good_route"}), frozenset({"goal"})),
    ]


def test_verified_history_changes_equal_depth_plan_tie_breaking():
    ledger = LearningLedger()
    add_history(ledger, "a_unproven", "bad", "success", "failure")
    add_history(ledger, "z_reliable", "good", "success", "success")
    guided = LearningGuidedPlanner(ledger).plan(
        WorldState(frozenset({"start"})), {"goal"}, forked_actions()
    )
    assert guided.result.reached_goal
    assert guided.result.actions == ("z_reliable", "finish_good")
    assert dict(guided.action_priorities)["z_reliable"] == 1.0
    assert dict(guided.evidence_counts)["z_reliable"] == 4


def test_unverified_or_insufficient_history_cannot_bias_planner():
    ledger = LearningLedger()
    ledger.record_prediction(Prediction("p", "z_reliable", "success", NOW))
    ledger.record_outcome(PredictionOutcome(
        "o", "p", "success", NOW + timedelta(seconds=1), "observer", False
    ))
    guided = LearningGuidedPlanner(ledger, min_verified_examples=1).plan(
        WorldState(frozenset({"start"})), {"goal"}, forked_actions()
    )
    assert dict(guided.action_priorities)["z_reliable"] == 0.0
    assert guided.result.actions == ("a_unproven", "finish_bad")


def test_minimum_verified_sample_threshold_is_enforced():
    ledger = LearningLedger()
    add_history(ledger, "z_reliable", "good", "success", "success")
    guided = LearningGuidedPlanner(ledger, min_verified_examples=5).plan(
        WorldState(frozenset({"start"})), {"goal"}, forked_actions()
    )
    assert dict(guided.action_priorities)["z_reliable"] == 0.0


def test_guided_planner_does_not_change_ledger_history():
    ledger = LearningLedger()
    add_history(ledger, "z_reliable", "good", "success", "success")
    before = (ledger.predictions(), ledger.outcomes())
    LearningGuidedPlanner(ledger).plan(
        WorldState(frozenset({"start"})), {"goal"}, forked_actions()
    )
    assert (ledger.predictions(), ledger.outcomes()) == before


def test_priority_validation_rejects_unknown_and_non_finite_values():
    planner = SymbolicPlanner()
    actions = [ActionOperator("a", frozenset(), frozenset({"goal"}))]
    with pytest.raises(ValueError, match="unknown actions"):
        planner.plan(WorldState(frozenset()), {"goal"}, actions,
                     action_priorities={"missing": 1.0})
    with pytest.raises(ValueError, match="finite"):
        planner.plan(WorldState(frozenset()), {"goal"}, actions,
                     action_priorities={"a": float("nan")})
