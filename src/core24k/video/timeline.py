"""Temporal quality evaluation over externally measured per-frame signals."""
from __future__ import annotations
from dataclasses import dataclass
from math import isfinite
from typing import Sequence

@dataclass(frozen=True)
class FrameSignal:
    index: int
    identity_score: float
    body_score: float
    pose_delta: float
    perceptual_change: float
    clothing_score: float | None = None
    landmark_jitter: float | None = None
    motion_smoothness: float | None = None
    body_ratio_delta: float | None = None

    def __post_init__(self) -> None:
        for name in ("identity_score", "body_score", "clothing_score", "motion_smoothness"):
            value = getattr(self, name)
            if value is not None and (not isfinite(value) or not 0 <= value <= 1):
                raise ValueError(f"{name} must be finite and in [0, 1]")
        for name in ("pose_delta", "perceptual_change", "landmark_jitter", "body_ratio_delta"):
            value = getattr(self, name)
            if value is not None and (not isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and non-negative")
        if type(self.index) is not int or self.index < 0:
            raise ValueError("frame index cannot be negative")

@dataclass(frozen=True)
class TemporalPolicy:
    identity_floor: float = .72
    anatomy_floor: float = .65
    clothing_floor: float = .60
    motion_floor: float = .35
    max_landmark_jitter: float = .20
    max_body_ratio_delta: float = .18

    def __post_init__(self) -> None:
        for name in ("identity_floor", "anatomy_floor", "clothing_floor", "motion_floor",
                     "max_landmark_jitter", "max_body_ratio_delta"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        for name in ("identity_floor", "anatomy_floor", "clothing_floor", "motion_floor"):
            if getattr(self, name) > 1:
                raise ValueError(f"{name} must be in [0, 1]")

@dataclass(frozen=True)
class TemporalReport:
    accepted: bool
    identity_drift_frames: tuple[int, ...]
    anatomy_drift_frames: tuple[int, ...]
    mean_pose_delta: float
    clothing_drift_frames: tuple[int, ...] = ()
    motion_drift_frames: tuple[int, ...] = ()
    geometry_drift_frames: tuple[int, ...] = ()
    mean_landmark_jitter: float | None = None
    failures: tuple[str, ...] = ()

def evaluate_timeline(frames: Sequence[FrameSignal], identity_floor: float = .72,
                      body_floor: float = .65, *, policy: TemporalPolicy | None = None) -> TemporalReport:
    """Apply hard temporal gates; missing optional metrics are never fabricated."""
    if policy is not None and (identity_floor != .72 or body_floor != .65):
        raise ValueError("pass thresholds either through policy or legacy arguments")
    active = policy or TemporalPolicy(identity_floor=identity_floor, anatomy_floor=body_floor)
    if not isinstance(frames, Sequence) or isinstance(frames, (str, bytes)) or not frames:
        raise ValueError("at least one frame signal is required")
    if any(not isinstance(frame, FrameSignal) for frame in frames):
        raise TypeError("timeline entries must be FrameSignal instances")
    ordered = sorted(frames, key=lambda frame: frame.index)
    if len({frame.index for frame in ordered}) != len(ordered):
        raise ValueError("frame indices must be unique")
    identity_bad = tuple(f.index for f in ordered if f.identity_score < active.identity_floor)
    anatomy_bad = tuple(f.index for f in ordered if f.body_score < active.anatomy_floor)
    clothing_bad = tuple(f.index for f in ordered if f.clothing_score is not None and f.clothing_score < active.clothing_floor)
    motion_bad = tuple(f.index for f in ordered if f.motion_smoothness is not None and f.motion_smoothness < active.motion_floor)
    geometry_bad = tuple(f.index for f in ordered if
        (f.landmark_jitter is not None and f.landmark_jitter > active.max_landmark_jitter) or
        (f.body_ratio_delta is not None and f.body_ratio_delta > active.max_body_ratio_delta))
    jitters = [f.landmark_jitter for f in ordered if f.landmark_jitter is not None]
    failures = tuple(name for name, bad in (
        ("identity drift", identity_bad), ("anatomy drift", anatomy_bad),
        ("clothing continuity drift", clothing_bad), ("motion smoothness below threshold", motion_bad),
        ("body geometry instability", geometry_bad)) if bad)
    return TemporalReport(not failures, identity_bad, anatomy_bad,
        sum(f.pose_delta for f in ordered) / len(ordered), clothing_bad, motion_bad,
        geometry_bad, sum(jitters) / len(jitters) if jitters else None, failures)
