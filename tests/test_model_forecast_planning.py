from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
import torch

from core24k.cognition.beliefs import Evidence, Proposition
from core24k.cognition.cycle import CognitiveCycle
from core24k.cognition.projection import proposition_fact
from core24k.cognition.symbolic import ActionOperator, SymbolicPlanner, WorldState


NOW = datetime(2026, 12, 12, 12, tzinfo=timezone.utc)


def test_native_forecast_costs_change_ranked_symbolic_routes():
    planner = SymbolicPlanner()
    initial = WorldState(frozenset({"ready"}))
    actions = (
        ActionOperator("fast_but_bad", frozenset({"ready"}), frozenset({"done"}), cost=1),
        ActionOperator("slower_but_good", frozenset({"ready"}), frozenset({"done"}), cost=1),
    )
    plans = planner.plan_alternatives(
        initial, {"done"}, actions, max_plans=2,
        action_forecast_costs={"fast_but_bad": 1.0, "slower_but_good": 0.0},
    )
    assert plans[0].actions == ("slower_but_good",)
    assert plans[0].total_cost == 1.0
    assert plans[1].actions == ("fast_but_bad",)
    assert plans[1].total_cost == 2.0


def test_cognitive_cycle_maps_native_utilities_and_confidence_to_routes():
    cycle = CognitiveCycle()
    ready = Proposition("task", "state", "ready")
    done = Proposition("task", "state", "done")
    cycle.beliefs.add(
        Evidence("ready-proof", ready, "verified-input", 0.96, NOW, True, "signed")
    )
    actions = (
        ActionOperator("low_forecast", frozenset({proposition_fact(ready)}),
                       frozenset({proposition_fact(done)}), cost=1),
        ActionOperator("high_forecast", frozenset({proposition_fact(ready)}),
                       frozenset({proposition_fact(done)}), cost=1),
    )
    output = SimpleNamespace(
        predicted_action_utilities=torch.tensor([[-0.8, 0.9]]),
        predicted_action_confidences=torch.tensor([[0.95, 0.95]]),
    )
    routes = cycle.compare_plans_with_model_forecasts(
        model_output=output, action_indices={"low_forecast": 0, "high_forecast": 1},
        known_propositions=(ready, done), goals=(done,), actions=actions,
        max_plans=2,
    )
    assert routes[0].plan.actions == ("high_forecast",)
    assert routes[1].plan.actions == ("low_forecast",)


def test_native_forecast_planning_rejects_incomplete_action_mapping():
    cycle = CognitiveCycle()
    output = SimpleNamespace(
        predicted_action_utilities=torch.tensor([[0.1]]),
        predicted_action_confidences=torch.tensor([[0.9]]),
    )
    action = ActionOperator("go", frozenset({"ready"}), frozenset({"done"}))
    with pytest.raises(ValueError, match="map every supplied action"):
        cycle.compare_plans_with_model_forecasts(
            model_output=output, action_indices={}, known_propositions=(),
            goals=(), actions=(action,),
        )


def test_verified_failure_cause_changes_future_native_route_choice():
    cycle = CognitiveCycle()
    ready = Proposition("task", "state", "ready")
    done = Proposition("task", "state", "done")
    cycle.beliefs.add(
        Evidence("ready-proof", ready, "verified-input", 0.96, NOW, True, "signed")
    )
    for index in range(4):
        forecast_id = f"climb-failure-{index}"
        cycle.forecast_calibrator.register(forecast_id, {
            "climb": (0.8, 0.9), "walk": (0.8, 0.9),
        })
        cycle.record_forecast_feedback(
            forecast_id, observed_actions=("climb",), observed_value=0.1,
            verified=True, provenance=f"signed-risk-{index}",
            error_reason="risk_underestimated",
        )
    actions = (
        ActionOperator("climb", frozenset({proposition_fact(ready)}),
                       frozenset({proposition_fact(done)}), cost=1),
        ActionOperator("walk", frozenset({proposition_fact(ready)}),
                       frozenset({proposition_fact(done)}), cost=1),
    )
    output = SimpleNamespace(
        predicted_action_utilities=torch.tensor([[0.8, 0.8]]),
        predicted_action_confidences=torch.tensor([[0.9, 0.9]]),
    )
    routes = cycle.compare_plans_with_model_forecasts(
        model_output=output, action_indices={"climb": 0, "walk": 1},
        known_propositions=(ready, done), goals=(done,), actions=actions,
        max_plans=2,
    )
    assert routes[0].plan.actions == ("walk",)
    assert routes[1].plan.actions == ("climb",)


def test_verified_plan_observation_automatically_trains_matching_forecast():
    cycle = CognitiveCycle()
    ready = Proposition("task", "state", "ready")
    done = Proposition("task", "state", "done")
    cycle.beliefs.add(
        Evidence("ready-proof", ready, "verified-input", 0.96, NOW, True, "signed")
    )
    action = ActionOperator(
        "climb", frozenset({proposition_fact(ready)}),
        frozenset({proposition_fact(done)}),
    )
    plan = cycle.plan(
        known_propositions=(ready, done), goals=(done,), actions=(action,),
    )
    cycle.record_plan("linked-plan", "planner", plan, created_at=NOW)
    cycle.forecast_calibrator.register("linked-plan", {"climb": (0.9, 0.95)})
    observation = cycle.observe_plan(
        "linked-plan", outcome_id="linked-outcome", observed_actions=("climb",),
        final_state=WorldState(frozenset({proposition_fact(done)})),
        observed_at=NOW, source="signed-monitor", verified=True,
        provenance="signed-execution", observed_value=0.2,
        error_reason="risk_underestimated",
    )
    assert observation.goal_achieved
    assert not cycle.forecast_calibrator.has_pending("linked-plan")
    record = cycle.forecast_calibrator.history("climb")[0]
    assert record.observed_value == 0.2
    assert record.error_reason == "risk_underestimated"


def test_persistent_intervention_outcomes_recalibrate_future_route_choice():
    from core24k.data.cognitive_experiences import CognitiveExperienceCorpus, CognitiveTrainingExample

    class Store:
        def load(self, *, context):
            corpus = CognitiveExperienceCorpus()
            for index in range(4):
                corpus.add(CognitiveTrainingExample(
                    example_id=f"intervention-{index}", group_id="controlled-study",
                    text=f"Verified intervention record {index}.", action_id="observe",
                    value_target=0.0, source="signed-intervention-monitor",
                    license_id="license:owned", rights_verified=True,
                    counterfactual_action_values={"unsafe_shortcut": -0.8, "safe_route": 0.8},
                ))
            return corpus

    cycle = CognitiveCycle()
    ready = Proposition("task", "state", "ready")
    done = Proposition("task", "state", "done")
    cycle.beliefs.add(
        Evidence("ready-proof", ready, "verified-input", 0.96, NOW, True, "signed")
    )
    actions = (
        ActionOperator("unsafe_shortcut", frozenset({proposition_fact(ready)}),
                       frozenset({proposition_fact(done)}), cost=1),
        ActionOperator("safe_route", frozenset({proposition_fact(ready)}),
                       frozenset({proposition_fact(done)}), cost=1),
    )
    routes = cycle.compare_plans_with_persistent_interventions(
        experience_store=Store(), store_context=object(),
        known_propositions=(ready, done), goals=(done,), actions=actions,
        max_plans=2, min_verified_examples=2,
    )
    assert routes[0].plan.actions == ("safe_route",)
    assert routes[1].plan.actions == ("unsafe_shortcut",)


def test_native_forecasts_are_corrected_by_persistent_intervention_history():
    from core24k.data.cognitive_experiences import CognitiveExperienceCorpus, CognitiveTrainingExample

    class Store:
        def load(self, *, context):
            corpus = CognitiveExperienceCorpus()
            for index in range(5):
                corpus.add(CognitiveTrainingExample(
                    example_id=f"durable-intervention-{index}", group_id="controlled-study",
                    text=f"Verified intervention {index}.", action_id="inspect",
                    value_target=0.0, source="signed-intervention-monitor",
                    license_id="license:owned", rights_verified=True,
                    counterfactual_action_values={"shortcut": -0.9, "safe": 0.9},
                ))
            return corpus

    cycle = CognitiveCycle()
    ready = Proposition("task", "state", "ready")
    done = Proposition("task", "state", "done")
    cycle.beliefs.add(
        Evidence("ready-proof", ready, "verified-input", 0.96, NOW, True, "signed")
    )
    actions = (
        ActionOperator("shortcut", frozenset({proposition_fact(ready)}),
                       frozenset({proposition_fact(done)}), cost=1),
        ActionOperator("safe", frozenset({proposition_fact(ready)}),
                       frozenset({proposition_fact(done)}), cost=1),
    )
    output = SimpleNamespace(
        predicted_action_utilities=torch.tensor([[0.7, 0.7]]),
        predicted_action_confidences=torch.tensor([[0.9, 0.9]]),
    )
    routes = cycle.compare_plans_with_model_forecasts(
        model_output=output, action_indices={"shortcut": 0, "safe": 1},
        known_propositions=(ready, done), goals=(done,), actions=actions,
        max_plans=2, experience_store=Store(), store_context=object(),
        min_intervention_examples=2,
    )
    assert routes[0].plan.actions == ("safe",)
    assert routes[1].plan.actions == ("shortcut",)


def test_verified_pairwise_feedback_reorders_model_forecast_plans():
    cycle = CognitiveCycle()
    cycle.record_strategy_comparison(
        "pair-1", observed_values={"shortcut": -0.8, "safe": 0.8},
        verified=True, provenance="signed-observation-1",
    )
    cycle.record_strategy_comparison(
        "pair-2", observed_values={"shortcut": -0.6, "safe": 0.7},
        verified=True, provenance="signed-observation-2",
    )
    ready = Proposition("task", "state", "ready")
    done = Proposition("task", "state", "done")
    cycle.beliefs.add(Evidence("ready-proof", ready, "verified-input", 0.96, NOW, True, "signed"))
    actions = (
        ActionOperator("shortcut", frozenset({proposition_fact(ready)}), frozenset({proposition_fact(done)}), cost=1),
        ActionOperator("safe", frozenset({proposition_fact(ready)}), frozenset({proposition_fact(done)}), cost=1),
    )
    output = SimpleNamespace(
        predicted_action_utilities=torch.tensor([[0.7, 0.7]]),
        predicted_action_confidences=torch.tensor([[0.9, 0.9]]),
    )
    routes = cycle.compare_plans_with_model_forecasts(
        model_output=output, action_indices={"shortcut": 0, "safe": 1},
        known_propositions=(ready, done), goals=(done,), actions=actions, max_plans=2,
    )
    assert routes[0].plan.actions == ("safe",)
