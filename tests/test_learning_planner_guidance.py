from datetime import datetime,timedelta,timezone
import pytest
from core24k.cognition import ActionOperator,SymbolicPlanner,WorldState
from core24k.learning import LearningLedger,Prediction,PredictionOutcome
from core24k.learning.planner_guidance import LearningGuidedPlanner
NOW=datetime(2026,12,12,10,tzinfo=timezone.utc)

def add_history(ledger,strategy,prefix,expected,observed,context_ref=None):
    for i in range(4):
        pid=f"{prefix}-p{i}"
        ledger.record_prediction(Prediction(pid,strategy,expected,NOW+timedelta(seconds=i),context_ref))
        ledger.record_outcome(PredictionOutcome(f"{prefix}-o{i}",pid,observed,NOW+timedelta(minutes=1,seconds=i),"verified-evaluator",True,f"evaluation:{prefix}:{i}"))

def actions():
    return [ActionOperator("a_unproven",frozenset({"start"}),frozenset({"bad_route"})),ActionOperator("z_reliable",frozenset({"start"}),frozenset({"good_route"})),ActionOperator("finish_bad",frozenset({"bad_route"}),frozenset({"goal"})),ActionOperator("finish_good",frozenset({"good_route"}),frozenset({"goal"}))]

def test_verified_history_guides_equal_depth_plan():
    l=LearningLedger();add_history(l,"a_unproven","bad","success","failure");add_history(l,"z_reliable","good","success","success")
    p=LearningGuidedPlanner(l).plan(WorldState(frozenset({"start"})),{"goal"},actions())
    assert p.result.actions==("z_reliable","finish_good") and dict(p.evidence_counts)["z_reliable"]==4

def test_unverified_history_is_ignored():
    l=LearningLedger();l.record_prediction(Prediction("p","z_reliable","success",NOW));l.record_outcome(PredictionOutcome("o","p","success",NOW+timedelta(seconds=1),"observer",False))
    p=LearningGuidedPlanner(l,min_verified_examples=1).plan(WorldState(frozenset({"start"})),{"goal"},actions())
    assert dict(p.action_priorities)["z_reliable"]==0.0 and p.result.actions==("a_unproven","finish_bad")

def test_minimum_sample_and_no_mutation():
    l=LearningLedger();add_history(l,"z_reliable","good","success","success");before=(l.predictions(),l.outcomes())
    p=LearningGuidedPlanner(l,min_verified_examples=5).plan(WorldState(frozenset({"start"})),{"goal"},actions())
    assert dict(p.action_priorities)["z_reliable"]==0.0 and before==(l.predictions(),l.outcomes())

def test_context_history_isolated_and_no_global_fallback():
    l=LearningLedger()
    add_history(l,"z_reliable","global","success","success")
    add_history(l,"a_unproven","ctx-a","success","failure","ctx-a")
    add_history(l,"z_reliable","ctx-b","success","failure","ctx-b")
    a=LearningGuidedPlanner(l).plan(WorldState(frozenset({"start"})),{"goal"},actions(),context_ref="ctx-a")
    b=LearningGuidedPlanner(l).plan(WorldState(frozenset({"start"})),{"goal"},actions(),context_ref="ctx-b")
    assert a.result.actions==("a_unproven","finish_bad")
    assert b.result.actions==("a_unproven","finish_bad")
    assert dict(a.evidence_counts)["z_reliable"]==0 and dict(b.evidence_counts)["z_reliable"]==4
    assert l.performance("z_reliable").verified_count==8
    assert l.performance("z_reliable",context_ref="ctx-a").verified_count==0

def test_context_validation():
    l=LearningLedger()
    with pytest.raises(ValueError,match="context_ref"): Prediction("p","s","ok",NOW," ")
    with pytest.raises(ValueError,match="positive integer"): LearningGuidedPlanner(l,min_verified_examples=True)
    with pytest.raises(ValueError,match="context_ref"): LearningGuidedPlanner(l).plan(WorldState(frozenset()),set(),[],context_ref=" ")


def test_verified_outcomes_can_correct_a_conflicting_neural_policy():
    ledger = LearningLedger()
    add_history(ledger, "a_unproven", "policy-bad", "success", "failure")
    add_history(ledger, "z_reliable", "policy-good", "success", "success")
    guided = LearningGuidedPlanner(ledger)
    fused, counts = guided.fuse_action_priorities(
        actions(),
        {"a_unproven": 0.9, "z_reliable": 0.1, "finish_bad": 0.5, "finish_good": 0.5},
    )
    assert fused["z_reliable"] > fused["a_unproven"]
    assert counts["a_unproven"] == counts["z_reliable"] == 4


def test_neural_scores_remain_unchanged_without_enough_verified_history():
    ledger = LearningLedger()
    add_history(ledger, "z_reliable", "small-sample", "success", "success")
    fused, counts = LearningGuidedPlanner(ledger, min_verified_examples=5).fuse_action_priorities(
        actions(), {"z_reliable": 0.8, "a_unproven": 0.2},
    )
    assert fused["z_reliable"] == 0.8
    assert fused["a_unproven"] == 0.2
    assert counts["z_reliable"] == 4


def test_numeric_verified_outcomes_refine_action_priority():
    ledger = LearningLedger()
    for index in range(4):
        for strategy, reward in (("low-reward", -0.8), ("high-reward", 0.8)):
            prediction_id = f"{strategy}-numeric-{index}"
            ledger.record_prediction(Prediction(
                prediction_id, strategy, "success", NOW + timedelta(seconds=index),
            ))
            ledger.record_outcome(PredictionOutcome(
                f"{prediction_id}-outcome", prediction_id, "success",
                NOW + timedelta(minutes=1, seconds=index), "verified-reward",
                True, f"signed:{prediction_id}", observed_value=reward,
            ))
    priorities, counts = LearningGuidedPlanner(ledger).action_priorities(
        actions() + [
            ActionOperator("low-reward", frozenset({"start"}), frozenset({"low"})),
            ActionOperator("high-reward", frozenset({"start"}), frozenset({"high"})),
        ],
    )
    assert priorities["high-reward"] > priorities["low-reward"]
    assert counts["high-reward"] == counts["low-reward"] == 4


def test_symbolic_guidance_penalizes_high_variance_observed_rewards():
    ledger = LearningLedger()
    for index, reward in enumerate((0.4, 0.4, 0.4, 0.4)):
        pid = f"stable-{index}"
        ledger.record_prediction(Prediction(pid, "stable", "success", NOW + timedelta(seconds=index)))
        ledger.record_outcome(PredictionOutcome(
            f"{pid}-outcome", pid, "success", NOW + timedelta(minutes=1, seconds=index),
            "verified-reward", True, f"signed:{pid}", observed_value=reward,
        ))
    for index, reward in enumerate((0.9, 0.9, -0.9, -0.9)):
        pid = f"volatile-{index}"
        ledger.record_prediction(Prediction(pid, "volatile", "success", NOW + timedelta(seconds=index)))
        ledger.record_outcome(PredictionOutcome(
            f"{pid}-outcome", pid, "success", NOW + timedelta(minutes=1, seconds=index),
            "verified-reward", True, f"signed:{pid}", observed_value=reward,
        ))
    actions_with_rewards = [
        ActionOperator("stable", frozenset({"start"}), frozenset({"stable"})),
        ActionOperator("volatile", frozenset({"start"}), frozenset({"volatile"})),
    ]
    priorities, _ = LearningGuidedPlanner(ledger).action_priorities(actions_with_rewards)
    assert priorities["stable"] > priorities["volatile"]
    assert ledger.performance("volatile").observed_value_stddev > ledger.performance("stable").observed_value_stddev


def test_policy_fusion_strength_grows_with_sample_count():
    ledger = LearningLedger()
    for index in range(12):
        pid = f"many-{index}"
        ledger.record_prediction(Prediction(pid, "z_reliable", "success", NOW + timedelta(seconds=index)))
        ledger.record_outcome(PredictionOutcome(
            f"{pid}-outcome", pid, "success", NOW + timedelta(minutes=1, seconds=index),
            "verified-reward", True, f"signed:{pid}", observed_value=0.8,
        ))
    guided = LearningGuidedPlanner(ledger)
    actions_list = actions()
    small_ledger = LearningLedger()
    add_history(small_ledger, "z_reliable", "few", "success", "success")
    few, _ = LearningGuidedPlanner(small_ledger).fuse_action_priorities(
        actions_list, {"z_reliable": 0.0},
    )
    many, _ = guided.fuse_action_priorities(actions_list, {"z_reliable": 0.0})
    assert many["z_reliable"] > few["z_reliable"]


def test_policy_fusion_trusts_stable_rewards_more_than_volatile_rewards():
    ledger = LearningLedger()
    for index, reward in enumerate((0.8, 0.8, 0.8, 0.8)):
        pid = f"stable-fusion-{index}"
        ledger.record_prediction(Prediction(pid, "stable", "success", NOW + timedelta(seconds=index)))
        ledger.record_outcome(PredictionOutcome(
            f"{pid}-outcome", pid, "success", NOW + timedelta(minutes=1, seconds=index),
            "verified-reward", True, f"signed:{pid}", observed_value=reward,
        ))
    for index, reward in enumerate((0.9, -0.9, 0.9, -0.9)):
        pid = f"volatile-fusion-{index}"
        ledger.record_prediction(Prediction(pid, "volatile", "success", NOW + timedelta(seconds=index)))
        ledger.record_outcome(PredictionOutcome(
            f"{pid}-outcome", pid, "success", NOW + timedelta(minutes=1, seconds=index),
            "verified-reward", True, f"signed:{pid}", observed_value=reward,
        ))
    ops = [
        ActionOperator("stable", frozenset({"start"}), frozenset({"stable"})),
        ActionOperator("volatile", frozenset({"start"}), frozenset({"volatile"})),
    ]
    fused, _ = LearningGuidedPlanner(ledger).fuse_action_priorities(
        ops, {"stable": 0.0, "volatile": 0.0},
    )
    assert fused["stable"] > fused["volatile"]
