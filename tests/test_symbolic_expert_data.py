import pytest

from core24k.cognition.symbolic import ActionOperator, WorldState
from core24k.data.cognitive_experiences import ActionOntology
from core24k.training.symbolic_teacher import PlanningTask, SymbolicExpertDataBuilder


def task(i):
    return PlanningTask(
        task_id=f"task-{i}", group_id=f"session-{i}",
        initial_state=WorldState(frozenset({f"ready-{i}"})),
        goals=(f"done-{i}",),
        actions=(
            ActionOperator("move", frozenset({f"ready-{i}"}), frozenset({f"middle-{i}"})),
            ActionOperator("finish", frozenset({f"middle-{i}"}), frozenset({f"done-{i}"})),
        ),
        source="owner-authored-symbolic-task", license_id="OWNER-ORIGINAL",
        rights_verified=True,
    )


def ontology():
    return ActionOntology("24k-planning-actions-v1", ("move", "finish", "STOP"))


def test_native_symbolic_planner_generates_action_and_value_demonstrations():
    corpus = SymbolicExpertDataBuilder().build((task(1),), ontology=ontology())
    examples = sorted(corpus.examples(), key=lambda item: item.value_target)
    assert len(examples) == 3
    assert [item.action_id for item in examples] == ["move", "finish", "STOP"]
    assert examples[0].value_target < examples[1].value_target < examples[2].value_target
    assert all(item.source == "owner-authored-symbolic-task" for item in examples)
    assert all(item.rights_verified for item in examples)
    assert "AVAILABLE_ACTIONS: STOP" in examples[-1].text


def test_generated_tasks_remain_grouped_for_leakage_safe_splits():
    corpus = SymbolicExpertDataBuilder().build(
        tuple(task(i) for i in range(30)), ontology=ontology()
    )
    splits = corpus.split(seed="held-out")
    groups = [{item.group_id for item in splits[name]} for name in ("train", "validation", "test")]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    assert sum(map(len, splits.values())) == 90


def test_builder_rejects_missing_stop_or_unlicensed_task():
    with pytest.raises(ValueError, match="STOP"):
        SymbolicExpertDataBuilder().build(
            (task(1),), ontology=ActionOntology("no-stop", ("move", "finish"))
        )
    with pytest.raises(PermissionError, match="verified rights"):
        unlicensed = PlanningTask(
            "bad", "group-bad", WorldState(frozenset({"ready"})), ("done",),
            (ActionOperator("move", frozenset({"ready"}), frozenset({"done"})),),
            "unknown", "unknown", False,
        )
        SymbolicExpertDataBuilder().build(
            (unlicensed,), ontology=ActionOntology("actions", ("move", "STOP"))
        )


def test_builder_rejects_tasks_without_a_plan_or_unknown_actions():
    impossible = PlanningTask(
        "impossible", "group", WorldState(frozenset({"ready"})), ("done",),
        (ActionOperator("move", frozenset({"never"}), frozenset({"done"})),),
        "owner", "OWNER", True,
    )
    with pytest.raises(ValueError, match="no verified planner solution"):
        SymbolicExpertDataBuilder().build(
            (impossible,), ontology=ActionOntology("actions", ("move", "STOP"))
        )
    with pytest.raises(ValueError, match="absent from the ontology"):
        SymbolicExpertDataBuilder().build(
            (task(1),), ontology=ActionOntology("actions", ("STOP",))
        )
