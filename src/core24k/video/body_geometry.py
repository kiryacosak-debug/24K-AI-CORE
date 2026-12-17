"""Compose canonical body-geometry checks into the video temporal evaluator."""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping, Protocol, Sequence

from ..identity.body_geometry import (
    BodyGeometryProfile,
    evaluate_body_geometry,
    measure_body_geometry,
)
from .timeline import FrameSignal


class FrameLandmarkExtractor(Protocol):
    def extract_frames(self, frames: Any) -> Sequence[Mapping[str, Sequence[float]]]: ...


class FrameSignalEvaluator(Protocol):
    def evaluate(self, frames: Any) -> list[FrameSignal]: ...


class BodyGeometryVideoEvaluator:
    """Add profile-relative geometry measurements to an existing frame evaluator.

    The wrapped evaluator remains responsible for identity, anatomy, clothing,
    pose and motion signals. This adapter replaces body_score with the stricter
    combined score and attaches measured body_ratio_delta for the temporal gate.
    """

    def __init__(
        self,
        *,
        base_evaluator: FrameSignalEvaluator,
        landmark_extractor: FrameLandmarkExtractor,
        profile: BodyGeometryProfile,
        max_relative_delta: float = 0.18,
        min_landmark_confidence: float = 0.35,
    ) -> None:
        profile.validate()
        if not 0.0 < max_relative_delta <= 1.0:
            raise ValueError("max_relative_delta must be in (0, 1]")
        if not 0.0 <= min_landmark_confidence <= 1.0:
            raise ValueError("min_landmark_confidence must be in [0, 1]")
        if not callable(getattr(base_evaluator, "evaluate", None)):
            raise TypeError("base_evaluator must provide evaluate()")
        if not callable(getattr(landmark_extractor, "extract_frames", None)):
            raise TypeError("landmark_extractor must provide extract_frames()")
        self.base_evaluator = base_evaluator
        self.landmark_extractor = landmark_extractor
        self.profile = profile
        self.max_relative_delta = max_relative_delta
        self.min_landmark_confidence = min_landmark_confidence

    def evaluate(self, frames: Any) -> list[FrameSignal]:
        signals = self.base_evaluator.evaluate(frames)
        landmarks = self.landmark_extractor.extract_frames(frames)
        if not isinstance(signals, list) or not all(isinstance(x, FrameSignal) for x in signals):
            raise TypeError("base evaluator must return a list of FrameSignal values")
        if len(landmarks) != len(signals) or not landmarks:
            raise ValueError("landmark extractor must return one landmark set per evaluated frame")
        if {item.index for item in signals} != set(range(len(landmarks))):
            raise ValueError("base evaluator frame indices must cover the complete ordered clip")
        by_index = {item.index: item for item in signals}
        result: list[FrameSignal] = []
        for index, frame_landmarks in enumerate(landmarks):
            measurement = measure_body_geometry(
                frame_landmarks, min_confidence=self.min_landmark_confidence,
            )
            report = evaluate_body_geometry(
                self.profile, measurement,
                max_relative_delta=self.max_relative_delta,
            )
            original = by_index[index]
            combined_score = min(original.body_score, report.score)
            prior_delta = original.body_ratio_delta or 0.0
            result.append(replace(
                original,
                body_score=combined_score,
                body_ratio_delta=max(prior_delta, report.max_relative_delta),
            ))
        return result
