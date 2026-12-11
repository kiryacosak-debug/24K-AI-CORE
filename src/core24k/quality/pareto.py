"""Pareto filtering avoids hiding identity/anatomy failures in one average."""
from __future__ import annotations

from .types import CandidateScore


def dominates(left: CandidateScore, right: CandidateScore) -> bool:
    if not left.eligible:
        return False
    left_values = left.as_dict()
    right_values = right.as_dict()
    common = left_values.keys() & right_values.keys()
    if not common:
        return False
    no_worse = all(left_values[key] >= right_values[key] for key in common)
    strictly_better = any(left_values[key] > right_values[key] for key in common)
    return no_worse and strictly_better


def pareto_front(candidates: tuple[CandidateScore, ...]) -> tuple[CandidateScore, ...]:
    return tuple(
        candidate for candidate in candidates
        if candidate.eligible and not any(
            other is not candidate and dominates(other, candidate)
            for other in candidates
        )
    )
