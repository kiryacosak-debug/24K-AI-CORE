"""Deterministic multi-objective candidate ranking using Pareto dominance.

Metrics must be supplied by separately licensed/validated evaluators. This
module ranks their outputs; it does not pretend to evaluate pixels itself.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import inf, isfinite
from typing import Mapping, Sequence


class Direction(str, Enum):
    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    metrics: Mapping[str, float]


@dataclass(frozen=True)
class RankedCandidate:
    candidate: Candidate
    front: int
    crowding_distance: float


def _validate(candidates: Sequence[Candidate],
              directions: Mapping[str, Direction]) -> None:
    if not directions:
        raise ValueError("at least one metric direction is required")
    if len({item.candidate_id for item in candidates}) != len(candidates):
        raise ValueError("candidate ids must be unique")
    expected = set(directions)
    for candidate in candidates:
        if not candidate.candidate_id.strip():
            raise ValueError("candidate id cannot be empty")
        if set(candidate.metrics) != expected:
            raise ValueError(f"{candidate.candidate_id}: metric keys do not match directions")
        if any(not isfinite(float(value)) for value in candidate.metrics.values()):
            raise ValueError(f"{candidate.candidate_id}: metrics must be finite")


def _value(candidate: Candidate, metric: str,
           directions: Mapping[str, Direction]) -> float:
    value = float(candidate.metrics[metric])
    return value if directions[metric] == Direction.MAXIMIZE else -value


def dominates(left: Candidate, right: Candidate,
              directions: Mapping[str, Direction]) -> bool:
    """True when left is no worse on every objective and better on at least one."""
    left_values = [_value(left, key, directions) for key in directions]
    right_values = [_value(right, key, directions) for key in directions]
    return all(a >= b for a, b in zip(left_values, right_values)) and any(
        a > b for a, b in zip(left_values, right_values)
    )


def pareto_fronts(candidates: Sequence[Candidate],
                  directions: Mapping[str, Direction]) -> list[list[Candidate]]:
    """Return nondominated fronts in deterministic order."""
    _validate(candidates, directions)
    remaining = list(candidates)
    fronts: list[list[Candidate]] = []
    while remaining:
        front = [
            candidate for candidate in remaining
            if not any(
                other.candidate_id != candidate.candidate_id
                and dominates(other, candidate, directions)
                for other in remaining
            )
        ]
        front.sort(key=lambda item: item.candidate_id)
        fronts.append(front)
        selected = {item.candidate_id for item in front}
        remaining = [item for item in remaining if item.candidate_id not in selected]
    return fronts


def crowding_distance(front: Sequence[Candidate],
                      directions: Mapping[str, Direction]) -> dict[str, float]:
    """NSGA-II crowding distance; boundary candidates receive infinity."""
    distances = {candidate.candidate_id: 0.0 for candidate in front}
    if len(front) <= 2:
        return {candidate.candidate_id: inf for candidate in front}
    for metric in directions:
        ordered = sorted(front, key=lambda item: _value(item, metric, directions))
        low = _value(ordered[0], metric, directions)
        high = _value(ordered[-1], metric, directions)
        distances[ordered[0].candidate_id] = inf
        distances[ordered[-1].candidate_id] = inf
        span = high - low
        if span <= 0:
            continue
        for index in range(1, len(ordered) - 1):
            candidate_id = ordered[index].candidate_id
            if distances[candidate_id] != inf:
                previous_value = _value(ordered[index - 1], metric, directions)
                next_value = _value(ordered[index + 1], metric, directions)
                distances[candidate_id] += (next_value - previous_value) / span
    return distances


def rank_candidates(candidates: Sequence[Candidate],
                    directions: Mapping[str, Direction]) -> list[RankedCandidate]:
    """Rank by Pareto front, then diversity within each front."""
    fronts = pareto_fronts(candidates, directions)
    ranked: list[RankedCandidate] = []
    for front_index, front in enumerate(fronts):
        distances = crowding_distance(front, directions)
        ordered = sorted(front, key=lambda item: (-distances[item.candidate_id],
                                                   item.candidate_id))
        ranked.extend(
            RankedCandidate(item, front_index, distances[item.candidate_id])
            for item in ordered
        )
    return ranked


def rank_accepted_candidates(
    candidates: Sequence[Candidate],
    accepted: Mapping[str, bool],
    directions: Mapping[str, Direction],
) -> list[RankedCandidate]:
    """Apply hard quality gates before Pareto ranking; rejected outputs never rank."""
    _validate(candidates, directions)
    missing = {item.candidate_id for item in candidates} - set(accepted)
    if missing:
        raise ValueError(f"missing hard-gate decisions for: {sorted(missing)}")
    eligible = [item for item in candidates if accepted[item.candidate_id]]
    return rank_candidates(eligible, directions)
