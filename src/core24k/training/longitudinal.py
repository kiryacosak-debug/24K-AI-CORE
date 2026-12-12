"""Longitudinal metric comparison with strict benchmark identity checks."""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Mapping

_HEX = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class LongitudinalComparison:
    comparable: bool
    previous_benchmark_sha256: str
    current_benchmark_sha256: str
    action_accuracy_delta: float | None
    value_mae_delta: float | None
    value_rmse_delta: float | None
    per_action_accuracy_deltas: tuple[tuple[str, float], ...]
    forgotten_actions: tuple[str, ...]
    status: str
    recommendation: str


def compare_benchmark_metrics(
    previous_metrics: Mapping[str, float],
    current_metrics: Mapping[str, float],
    *,
    previous_benchmark_sha256: str,
    current_benchmark_sha256: str,
    accuracy_tolerance: float = 0.0,
    error_tolerance: float = 0.0,
) -> LongitudinalComparison:
    """Compare two model versions only on the exact same benchmark content.

    Accuracy delta is positive when better. Error deltas are positive when worse.
    The result describes only these measured tasks, not general intelligence.
    """
    for digest in (previous_benchmark_sha256, current_benchmark_sha256):
        if not isinstance(digest, str) or not _HEX.fullmatch(digest):
            raise ValueError("benchmark fingerprints must be SHA-256 digests")
    if (
        not math.isfinite(accuracy_tolerance) or not math.isfinite(error_tolerance)
        or accuracy_tolerance < 0 or error_tolerance < 0
    ):
        raise ValueError("comparison tolerances must be finite and non-negative")
    if previous_benchmark_sha256 != current_benchmark_sha256:
        return LongitudinalComparison(
            False, previous_benchmark_sha256, current_benchmark_sha256,
            None, None, None, (), (), "incomparable",
            "Benchmark content changed; do not interpret metric differences as learning progress.",
        )

    def metric(source, name):
        value = float(source[name])
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        if name == "action_accuracy" and not 0.0 <= value <= 1.0:
            raise ValueError("action_accuracy must be between zero and one")
        if name in {"value_mae", "value_rmse"} and value < 0.0:
            raise ValueError(f"{name} cannot be negative")
        return value

    accuracy = metric(current_metrics, "action_accuracy") - metric(previous_metrics, "action_accuracy")
    mae = metric(current_metrics, "value_mae") - metric(previous_metrics, "value_mae")
    rmse = metric(current_metrics, "value_rmse") - metric(previous_metrics, "value_rmse")
    def action_scores(source):
        rows = source.get("per_action_accuracy")
        if rows is None:
            return {}
        if not isinstance(rows, (list, tuple)):
            raise ValueError("per_action_accuracy must be a sequence")
        scores = {}
        for row in rows:
            if not isinstance(row, Mapping) or not isinstance(row.get("action"), str):
                raise ValueError("per-action metric rows require an action name")
            name = row["action"]
            score = float(row["accuracy"])
            if not math.isfinite(score) or not 0.0 <= score <= 1.0 or name in scores:
                raise ValueError("per-action accuracy must be unique, finite, and between zero and one")
            scores[name] = score
        return scores

    old_actions = action_scores(previous_metrics)
    new_actions = action_scores(current_metrics)
    if bool(old_actions) != bool(new_actions) or old_actions.keys() != new_actions.keys():
        raise ValueError("per-action benchmark coverage changed despite matching benchmark fingerprint")
    action_deltas = tuple(
        (name, new_actions[name] - old_actions[name])
        for name in sorted(old_actions.keys() & new_actions.keys())
    )
    forgotten = tuple(name for name, delta in action_deltas if delta < -accuracy_tolerance)
    regression = (
        accuracy < -accuracy_tolerance or mae > error_tolerance
        or rmse > error_tolerance or bool(forgotten)
    )
    improvement = (
        accuracy > accuracy_tolerance or mae < -error_tolerance
        or rmse < -error_tolerance
        or any(delta > accuracy_tolerance for _, delta in action_deltas)
    )
    status = "regression" if regression else "improved" if improvement else "stable"
    recommendation = (
        "Review the candidate and consider rollback to the prior approved version; activation is never automatic."
        if regression else
        "Measured improvement on this fixed benchmark; verify other capabilities before activation."
        if improvement else
        "No material change on this benchmark; retain the currently approved version."
    )
    return LongitudinalComparison(
        True, previous_benchmark_sha256, current_benchmark_sha256,
        accuracy, mae, rmse, action_deltas, forgotten, status, recommendation,
    )
