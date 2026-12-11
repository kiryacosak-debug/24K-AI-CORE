"""Typed, provenance-aware visual conditioning contracts.

These contracts describe features produced by external or native preprocessors.
They do not perform face recognition, pose estimation, or depth estimation.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isfinite


class VisualKind(str, Enum):
    IDENTITY = "identity"
    POSE = "pose"
    DEPTH = "depth"
    EDIT = "edit"


@dataclass(frozen=True)
class Provenance:
    producer: str
    revision: str
    source_id: str
    rights_verified: bool

    def validate(self) -> None:
        if not all(value.strip() for value in (self.producer, self.revision, self.source_id)):
            raise ValueError("producer, revision and source_id are required")
        if not self.rights_verified:
            raise ValueError("visual condition source rights must be verified")


@dataclass(frozen=True)
class IdentityCondition:
    """Reference-character feature vector; not a real-person identity claim."""
    embedding: tuple[float, ...]
    encoder_id: str
    encoder_revision: str
    alignment: str
    confidence: float
    provenance: Provenance

    def validate(self) -> None:
        self.provenance.validate()
        if not self.embedding or not all(isfinite(v) for v in self.embedding):
            raise ValueError("identity embedding must be non-empty and finite")
        if not self.encoder_id.strip() or not self.encoder_revision.strip():
            raise ValueError("identity encoder id and revision are required")
        if not self.alignment.strip():
            raise ValueError("identity alignment metadata is required")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("identity confidence must be in [0, 1]")


@dataclass(frozen=True)
class PoseKeypoint:
    x: float
    y: float
    confidence: float
    label: str

    def validate(self) -> None:
        if not all(isfinite(v) for v in (self.x, self.y, self.confidence)):
            raise ValueError("pose coordinates and confidence must be finite")
        if not 0.0 <= self.x <= 1.0 or not 0.0 <= self.y <= 1.0:
            raise ValueError("pose coordinates must be normalized to [0, 1]")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("keypoint confidence must be in [0, 1]")
        if not self.label.strip():
            raise ValueError("keypoint label is required")


@dataclass(frozen=True)
class PoseCondition:
    keypoints: tuple[PoseKeypoint, ...]
    source_width: int
    source_height: int
    coordinate_frame: str
    provenance: Provenance

    def validate(self) -> None:
        self.provenance.validate()
        if self.source_width <= 0 or self.source_height <= 0:
            raise ValueError("pose source dimensions must be positive")
        if not self.coordinate_frame.strip():
            raise ValueError("pose coordinate frame is required")
        if not self.keypoints:
            raise ValueError("pose must contain at least one keypoint")
        for point in self.keypoints:
            point.validate()


@dataclass(frozen=True)
class SpatialCondition:
    """Channel-first flattened map with explicit spatial dimensions and units."""
    values: tuple[float, ...]
    channels: int
    height: int
    width: int
    value_range: tuple[float, float]
    units: str
    provenance: Provenance

    def validate(self) -> None:
        self.provenance.validate()
        if min(self.channels, self.height, self.width) <= 0:
            raise ValueError("condition map dimensions must be positive")
        if len(self.values) != self.channels * self.height * self.width:
            raise ValueError("condition map length does not match C*H*W")
        low, high = self.value_range
        if not isfinite(low) or not isfinite(high) or low > high:
            raise ValueError("invalid condition value range")
        if not self.units.strip():
            raise ValueError("condition units must be explicit")
        if not all(isfinite(v) and low <= v <= high for v in self.values):
            raise ValueError("condition map values must be finite and inside declared range")


@dataclass(frozen=True)
class EditCondition:
    width: int
    height: int
    edit_mask: bytes
    protected_mask: bytes
    provenance: Provenance

    def validate(self) -> None:
        self.provenance.validate()
        if self.width <= 0 or self.height <= 0:
            raise ValueError("edit dimensions must be positive")
        expected = self.width * self.height
        if len(self.edit_mask) != expected or len(self.protected_mask) != expected:
            raise ValueError("edit and protected masks must match width*height")
        if any(value not in (0, 1, 255) for value in self.edit_mask + self.protected_mask):
            raise ValueError("mask values must be 0, 1, or 255")
        for edit, protected in zip(self.edit_mask, self.protected_mask):
            if edit and protected:
                raise ValueError("edit and protected masks must not overlap")


@dataclass(frozen=True)
class VisualConditionBundle:
    identity: IdentityCondition | None = None
    pose: PoseCondition | None = None
    depth: SpatialCondition | None = None
    edit: EditCondition | None = None

    def validate(self) -> None:
        for condition in (self.identity, self.pose, self.depth, self.edit):
            if condition is not None:
                condition.validate()
