from __future__ import annotations

import math
import pytest

from core24k.evaluation.pareto import (
    Candidate, Direction, dominates, pareto_fronts, rank_candidates,
    rank_accepted_candidates,
)

DIRECTIONS = {
    "identity": Direction.MAXIMIZE,
    "realism": Direction.MAXIMIZE,
    "latency": Direction.MINIMIZE,
}


def test_pareto_front_keeps_tradeoffs_and_removes_dominated():
    candidates = [
        Candidate("a", {"identity": .95, "realism": .8, "latency": 5}),
        Candidate("b", {"identity": .8, "realism": .95, "latency": 4}),
        Candidate("c", {"identity": .7, "realism": .7, "latency": 8}),
        Candidate("d", {"identity": .95, "realism": .8, "latency": 7}),
    ]
    fronts = pareto_fronts(candidates, DIRECTIONS)
    assert {item.candidate_id for item in fronts[0]} == {"a", "b"}
    assert {item.candidate_id for item in fronts[1]} == {"d"}
    assert {item.candidate_id for item in fronts[2]} == {"c"}


def test_minimize_direction_is_respected():
    left = Candidate("fast", {"identity": .8, "realism": .8, "latency": 2})
    right = Candidate("slow", {"identity": .8, "realism": .8, "latency": 5})
    assert dominates(left, right, DIRECTIONS)


def test_hard_gate_filter_runs_before_ranking():
    candidates = [
        Candidate("valid", {"identity": .9, "realism": .8, "latency": 3}),
        Candidate("invalid", {"identity": 1.0, "realism": 1.0, "latency": 1}),
    ]
    ranked = rank_accepted_candidates(
        candidates, {"valid": True, "invalid": False}, DIRECTIONS
    )
    assert [item.candidate.candidate_id for item in ranked] == ["valid"]


def test_rank_is_deterministic_and_boundaries_have_infinite_distance():
    candidates = [
        Candidate("a", {"identity": .9, "realism": .6, "latency": 4}),
        Candidate("b", {"identity": .6, "realism": .9, "latency": 4}),
        Candidate("c", {"identity": .75, "realism": .75, "latency": 4}),
    ]
    ranked = rank_candidates(candidates, DIRECTIONS)
    assert math.isinf(ranked[0].crowding_distance)
    assert [x.candidate.candidate_id for x in ranked] == [
        x.candidate.candidate_id for x in rank_candidates(candidates, DIRECTIONS)
    ]


def test_invalid_or_nonfinite_metrics_are_rejected():
    with pytest.raises(ValueError, match="finite"):
        pareto_fronts([Candidate("x", {"identity": float("nan"),
                                       "realism": .5, "latency": 1})], DIRECTIONS)
