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
    if accuracy_tolerance < 0 or error_tolerance < 0:
        raise ValueError("comparison tolerances cannot be negative")
    if previous_benchmark_sha256 != current_benchmark_sha256:
        return LongitudinalComparison(
            False, previous_benchmark_sha256, current_benchmark_sha256,
            None, None, None, "incomparable",
            "Benchmark content changed; do not interpret metric differences as learning progress.",
        )

    def metric(source, name):
        value = float(source[name])
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        return value

    accuracy = metric(current_metrics, "action_accuracy") - metric(previous_metrics, "action_accuracy")
    mae = metric(current_metrics, "value_mae") - metric(previous_metrics, "value_mae")
    rmse = metric(current_metrics, "value_rmse") - metric(previous_metrics, "value_rmse")
    regression = accuracy < -accuracy_tolerance or mae > error_tolerance or rmse > error_tolerance
    improvement = accuracy > accuracy_tolerance or mae < -error_tolerance or rmse < -error_tolerance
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
        accuracy, mae, rmse, status, recommendation,
    )
