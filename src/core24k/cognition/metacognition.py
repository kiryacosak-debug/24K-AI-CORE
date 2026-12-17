"""Deterministic metacognitive audit for confidence, evidence, and known limits.

This layer reports whether a cognitive result should proceed, be reviewed, or
defer. It does not claim introspective access to hidden model reasoning and
never changes model weights, beliefs, or policies.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Iterable


class MetacognitiveDisposition(str, Enum):
    PROCEED = "proceed"
    REVIEW = "review"
    DEFER = "defer"


@dataclass(frozen=True)
class MetacognitiveAssessment:
    disposition: MetacognitiveDisposition
    confidence: float
    evidence_count: int
    independent_source_count: int
    reason_codes: tuple[str, ...]
    declared_limits: tuple[str, ...]


class MetacognitiveController:
    """Audit explicit runtime signals; fail closed on invalid or unsafe signals."""

    def __init__(
        self, *, minimum_confidence: float = 0.65,
        minimum_evidence: int = 1, minimum_independent_sources: int = 1,
    ) -> None:
        for name, value in (("minimum_confidence", minimum_confidence),):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be finite and in [0, 1]")
        for name, value in (
            ("minimum_evidence", minimum_evidence),
            ("minimum_independent_sources", minimum_independent_sources),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        self.minimum_confidence = float(minimum_confidence)
        self.minimum_evidence = minimum_evidence
        self.minimum_independent_sources = minimum_independent_sources

    def assess(
        self, *, confidence: float, evidence_count: int,
        independent_source_count: int, unresolved_conflicts: int = 0,
        missing_context: Iterable[str] = (), output_finite: bool = True,
        unsupported_modalities: Iterable[str] = (),
    ) -> MetacognitiveAssessment:
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise TypeError("confidence must be numeric")
        if not math.isfinite(float(confidence)) or not 0.0 <= float(confidence) <= 1.0:
            raise ValueError("confidence must be finite and in [0, 1]")
        for name, value in (
            ("evidence_count", evidence_count),
            ("independent_source_count", independent_source_count),
            ("unresolved_conflicts", unresolved_conflicts),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if type(output_finite) is not bool:
            raise TypeError("output_finite must be boolean")
        missing = tuple(sorted({str(item).strip() for item in missing_context if str(item).strip()}))
        unsupported = tuple(sorted({str(item).strip() for item in unsupported_modalities if str(item).strip()}))
        reasons: list[str] = []
        limits: list[str] = []
        if not output_finite:
            reasons.append("non_finite_model_output")
        if unresolved_conflicts:
            reasons.append("unresolved_evidence_conflicts")
            limits.append("Evidence contains unresolved conflicts.")
        if missing:
            reasons.append("required_context_missing")
            limits.extend(f"Missing context: {item}" for item in missing)
        if unsupported:
            reasons.append("unsupported_input_modality")
            limits.extend(f"Unsupported modality: {item}" for item in unsupported)
        if evidence_count < self.minimum_evidence:
            reasons.append("insufficient_evidence")
            limits.append("Evidence volume is below the configured minimum.")
        if independent_source_count < self.minimum_independent_sources:
            reasons.append("insufficient_source_diversity")
            limits.append("Independent source support is below the configured minimum.")
        if float(confidence) < self.minimum_confidence:
            reasons.append("confidence_below_threshold")
            limits.append("Model confidence is below the configured threshold.")

        hard_stop = (
            not output_finite or bool(missing) or bool(unsupported)
        )
        if hard_stop:
            disposition = MetacognitiveDisposition.DEFER
        elif unresolved_conflicts or evidence_count < self.minimum_evidence or (
            independent_source_count < self.minimum_independent_sources
        ) or float(confidence) < self.minimum_confidence:
            disposition = MetacognitiveDisposition.REVIEW
        else:
            disposition = MetacognitiveDisposition.PROCEED
        return MetacognitiveAssessment(
            disposition=disposition,
            confidence=float(confidence),
            evidence_count=evidence_count,
            independent_source_count=independent_source_count,
            reason_codes=tuple(reasons),
            declared_limits=tuple(limits),
        )
