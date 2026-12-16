"""Explicit, separately weighted conditioning channels."""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum

class Channel(str, Enum):
    TEXT="text"
    FACE_IDENTITY="face_identity"
    BODY_GEOMETRY="body_geometry"
    POSE="pose"
    DEPTH="depth"
    SCENE="scene"
    EDIT_MASK="edit_mask"
    MOTION="motion"

@dataclass(frozen=True)
class Condition:
    channel: Channel
    reference_id: str
    strength: float = 1.0
    required: bool = False

    def __post_init__(self) -> None:
        if not self.reference_id.strip():
            raise ValueError("conditioning reference_id cannot be empty")
        if not 0.0 <= self.strength <= 2.0:
            raise ValueError("conditioning strength must be in [0, 2]")

@dataclass(frozen=True)
class ConditioningPlan:
    conditions: tuple[Condition, ...]

    def validate(self) -> None:
        channels = [item.channel for item in self.conditions]
        if len(channels) != len(set(channels)):
            raise ValueError("one explicit condition per channel is allowed")
        if Channel.TEXT not in channels:
            raise ValueError("text condition is required")
        if Channel.FACE_IDENTITY in channels and Channel.BODY_GEOMETRY not in channels:
            # Face-only references are valid; body geometry is intentionally independent.
            return
