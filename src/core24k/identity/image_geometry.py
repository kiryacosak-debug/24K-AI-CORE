"""Canonical body-geometry evaluator adapter for generated image tensors."""
from __future__ import annotations

from typing import Any, Mapping, Protocol, Sequence

from .body_geometry import (
    BodyGeometryProfile,
    BodyGeometryReport,
    evaluate_body_geometry,
    measure_body_geometry,
)


class ImageLandmarkExtractor(Protocol):
    """Deployment-provided pose model; returns normalized named landmarks."""
    def extract_landmarks(self, image: Any) -> Mapping[str, Sequence[float]]: ...


class BodyGeometryImageEvaluator:
    """Measure one decoded [3,H,W] image against an approved character profile."""

    def __init__(
        self,
        *,
        landmark_extractor: ImageLandmarkExtractor,
        profile: BodyGeometryProfile,
        max_relative_delta: float = 0.18,
        min_landmark_confidence: float = 0.35,
    ) -> None:
        profile.validate()
        if not 0.0 < max_relative_delta <= 1.0:
            raise ValueError("max_relative_delta must be in (0, 1]")
        if not 0.0 <= min_landmark_confidence <= 1.0:
            raise ValueError("min_landmark_confidence must be in [0, 1]")
        if not callable(getattr(landmark_extractor, "extract_landmarks", None)):
            raise TypeError("landmark_extractor must provide extract_landmarks()")
        self.landmark_extractor = landmark_extractor
        self.profile = profile
        self.max_relative_delta = max_relative_delta
        self.min_landmark_confidence = min_landmark_confidence

    def evaluate(self, image: Any) -> BodyGeometryReport:
        if getattr(image, "ndim", None) != 3 or image.shape[0] != 3:
            raise ValueError("image evaluator requires a [3,H,W] RGB tensor")
        landmarks = self.landmark_extractor.extract_landmarks(image)
        measurement = measure_body_geometry(
            landmarks, min_confidence=self.min_landmark_confidence,
        )
        return evaluate_body_geometry(
            self.profile, measurement,
            max_relative_delta=self.max_relative_delta,
        )
