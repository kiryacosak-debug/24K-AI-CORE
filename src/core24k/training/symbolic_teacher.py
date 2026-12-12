"""Generate traceable action/value demonstrations from the native symbolic planner."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable

from core24k.cognition.symbolic import ActionOperator, SymbolicPlanner, WorldState
from core24k.data.cognitive_experiences import (
    ActionOntology, CognitiveExperienceCorpus, CognitiveTrainingExample,
)


@dataclass(frozen=True)
class PlanningTask:
    task_id: str
    group_id: str
    initial_state: WorldState
    goals: tuple[str, ...]
    actions: tuple[ActionOperator, ...]
    source: str
    license_id: str
    rights_verified: bool

    def __post_init__(self) -> None:
        for name in ("task_id", "group_id", "source", "license_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
            object.__setattr__(self, name, value.strip())
        if not isinstance(self.initial_state, WorldState):
            raise TypeError("initial_state must be a WorldState")
        if not isinstance(self.goals, tuple) or not self.goals:
            raise ValueError("goals must be a non-empty tuple")
        if any(not isinstance(item, str) or not item.strip() for item in self.goals):
            raise ValueError("goals must contain non-empty strings")
        if not isinstance(self.actions, tuple) or not self.actions:
            raise ValueError("actions must be a non-empty tuple")
        if any(not isinstance(item, ActionOperator) for item in self.actions):
            raise TypeError("actions must contain ActionOperator values")
        if not isinstance(self.rights_verified, bool):
            raise ValueError("rights_verified must be boolean")
        if not self.rights_verified:
            raise PermissionError("planning task requires verified rights for its source data")


class SymbolicExpertDataBuilder:
    """Create supervised traces from planner solutions, never from an external model."""

    STOP_ACTION = "STOP"
    INTERNAL_SOURCE = "24K-native-symbolic-planner"

    def __init__(self, planner: SymbolicPlanner | None = None) -> None:
        self.planner = planner if planner is not None else SymbolicPlanner()

    @staticmethod
    def _observation(task: PlanningTask, state: WorldState, goals: tuple[str, ...],
                     applicable: tuple[str, ...], step: int) -> str:
        facts = sorted(state.facts)
        return (
            f"TASK: {task.task_id}\n"
            f"STEP: {step}\n"
            f"STATE: {' | '.join(facts)}\n"
            f"GOAL: {' | '.join(sorted(goals))}\n"
            f"AVAILABLE_ACTIONS: {' | '.join(applicable)}\n"
            "CHOOSE_ACTION:"
        )

    def build(
        self,
        tasks: Iterable[PlanningTask],
        *,
        ontology: ActionOntology,
    ) -> CognitiveExperienceCorpus:
        if not isinstance(ontology, ActionOntology):
            raise TypeError("ontology must be an ActionOntology")
        if self.STOP_ACTION not in ontology.action_ids:
            raise ValueError("action ontology must include STOP")
        corpus = CognitiveExperienceCorpus()
        seen_tasks: set[str] = set()
        for task in tuple(tasks):
            if not isinstance(task, PlanningTask):
                raise TypeError("tasks must contain PlanningTask values")
            if task.task_id in seen_tasks:
                raise ValueError("task_id values must be unique")
            seen_tasks.add(task.task_id)
            if any(action.action_id not in ontology.action_ids for action in task.actions):
                raise ValueError(f"task {task.task_id!r} uses an action absent from the ontology")
            action_map = {action.action_id: action for action in task.actions}
            if len(action_map) != len(task.actions):
                raise ValueError(f"task {task.task_id!r} contains duplicate action IDs")
            plan = self.planner.plan(task.initial_state, task.goals, task.actions)
            if not plan.reached_goal:
                raise ValueError(
                    f"task {task.task_id!r} has no verified planner solution: {plan.reason}"
                )
            state = task.initial_state
            for index, action_id in enumerate(plan.actions):
                applicable = tuple(sorted(
                    action.action_id for action in task.actions if action.applicable(state)
                ))
                if action_id not in applicable:
                    raise RuntimeError("planner trace contains an inapplicable action")
                remaining = len(plan.actions) - index
                text = self._observation(task, state, task.goals, applicable, index)
                example_id = hashlib.sha256(
                    f"{task.task_id}:{index}:{action_id}".encode("utf-8")
                ).hexdigest()[:24]
                corpus.add(CognitiveTrainingExample(
                    example_id=example_id,
                    group_id=task.group_id,
                    text=text,
                    action_id=action_id,
                    value_target=1.0 / (remaining + 1),
                    source=task.source,
                    license_id=task.license_id,
                    rights_verified=task.rights_verified,
                ))
                state = action_map[action_id].apply(state)
            if not state.satisfies(task.goals):
                raise RuntimeError("planner trace did not reach the declared goal")
            applicable = tuple(sorted(
                action.action_id for action in task.actions if action.applicable(state)
            ))
            stop_text = self._observation(task, state, task.goals, applicable, len(plan.actions))
            stop_id = hashlib.sha256(
                f"{task.task_id}:terminal:STOP".encode("utf-8")
            ).hexdigest()[:24]
            corpus.add(CognitiveTrainingExample(
                example_id=stop_id,
                group_id=task.group_id,
                text=stop_text,
                action_id=self.STOP_ACTION,
                value_target=1.0,
                source=task.source,
                license_id=task.license_id,
                rights_verified=task.rights_verified,
            ))
        if not seen_tasks:
            raise ValueError("at least one planning task is required")
        return corpus
