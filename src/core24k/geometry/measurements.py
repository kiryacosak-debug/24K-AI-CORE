"""Geometry measurements are estimates, not recovered physical truth."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Landmark:
    name: str
    x: float
    y: float
    confidence: float


@dataclass(frozen=True)
class RatioEstimate:
    name: str
    value: float
    confidence: float
    source: str

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        if self.value <= 0:
            raise ValueError("ratio estimate must be positive")


def compare_geometry(
    reference: tuple[RatioEstimate, ...],
    candidate: tuple[RatioEstimate, ...],
    tolerance: float = 0.12,
    minimum_confidence: float = 0.55,
) -> tuple[str, ...]:
    """Return warnings for comparable ratios outside relative tolerance."""
    ref_map = {item.name: item for item in reference}
    cand_map = {item.name: item for item in candidate}
    warnings: list[str] = []
    for name in sorted(ref_map.keys() & cand_map.keys()):
        left, right = ref_map[name], cand_map[name]
        if min(left.confidence, right.confidence) < minimum_confidence:
            warnings.append(f"{name}: insufficient confidence; comparison skipped")
            continue
        relative_error = abs(right.value - left.value) / left.value
        if relative_error > tolerance:
            warnings.append(f"{name}: estimated relative deviation {relative_error:.3f}")
    return tuple(warnings)
