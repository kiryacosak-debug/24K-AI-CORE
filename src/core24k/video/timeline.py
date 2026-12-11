"""Video frame sampling and temporal consistency measurements."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence

@dataclass(frozen=True)
class FrameSignal:
    index: int
    identity_score: float
    body_score: float
    pose_delta: float
    perceptual_change: float

    def __post_init__(self) -> None:
        for name in ("identity_score", "body_score"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.pose_delta < 0 or self.perceptual_change < 0:
            raise ValueError("temporal deltas cannot be negative")

@dataclass(frozen=True)
class TemporalReport:
    accepted: bool
    identity_drift_frames: tuple[int, ...]
    anatomy_drift_frames: tuple[int, ...]
    mean_pose_delta: float

def evaluate_timeline(frames: Sequence[FrameSignal], identity_floor: float = .72,
                      body_floor: float = .65) -> TemporalReport:
    if not frames:
        raise ValueError("at least one frame signal is required")
    ordered = sorted(frames, key=lambda frame: frame.index)
    if len({frame.index for frame in ordered}) != len(ordered):
        raise ValueError("frame indices must be unique")
    identity_bad = tuple(f.index for f in ordered if f.identity_score < identity_floor)
    body_bad = tuple(f.index for f in ordered if f.body_score < body_floor)
    mean_pose = sum(f.pose_delta for f in ordered) / len(ordered)
    return TemporalReport(not identity_bad and not body_bad, identity_bad, body_bad, mean_pose)
