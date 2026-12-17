"""Versioned canonical character identity profiles shared by image and video.

Profiles are immutable snapshots. A new face/body reference requires a new
profile version; generated outputs never promote themselves into canon.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .body_geometry import BodyGeometryProfile
from .reference_bank import IdentityReferenceBank


@dataclass(frozen=True)
class CharacterIdentityProfile:
    character_id: str
    version: int
    canonical_face_reference_id: str
    canonical_pose_reference_id: str | None = None
    body_geometry: BodyGeometryProfile | None = None
    attributes: Mapping[str, str] | None = None

    def validate(self, reference_bank: IdentityReferenceBank) -> None:
        if not self.character_id.strip() or self.version < 1:
            raise ValueError("character ID and positive identity profile version are required")
        if not self.canonical_face_reference_id.strip():
            raise ValueError("canonical face reference is required")
        face = reference_bank.get(self.canonical_face_reference_id)
        if face.character_id != self.character_id:
            raise ValueError("canonical face reference belongs to another character")
        if self.canonical_pose_reference_id:
            pose = reference_bank.get(self.canonical_pose_reference_id)
            if pose.character_id != self.character_id:
                raise ValueError("canonical pose reference belongs to another character")
        if self.body_geometry is not None:
            self.body_geometry.validate()
            if self.body_geometry.character_id != self.character_id:
                raise ValueError("body geometry profile belongs to another character")


class CharacterIdentityProfileRegistry:
    """In-memory immutable profile registry; persistence is deployment supplied."""

    def __init__(self, reference_bank: IdentityReferenceBank) -> None:
        self.reference_bank = reference_bank
        self._profiles: dict[tuple[str, int], CharacterIdentityProfile] = {}
        self._latest: dict[str, int] = {}

    def register(self, profile: CharacterIdentityProfile) -> None:
        profile.validate(self.reference_bank)
        key = (profile.character_id, profile.version)
        if key in self._profiles:
            raise ValueError("identity profile versions are immutable")
        expected = self._latest.get(profile.character_id, 0) + 1
        if profile.version != expected:
            raise ValueError(f"identity profile version must be the next version: {expected}")
        self._profiles[key] = profile
        self._latest[profile.character_id] = profile.version

    def get(self, character_id: str, version: int | None = None) -> CharacterIdentityProfile:
        if not character_id.strip():
            raise ValueError("character ID is required")
        selected = self._latest.get(character_id) if version is None else version
        if selected is None:
            raise LookupError("no canonical identity profile is registered for this character")
        try:
            return self._profiles[(character_id, selected)]
        except KeyError as exc:
            raise LookupError("canonical identity profile version is unavailable") from exc

    def latest_version(self, character_id: str) -> int | None:
        return self._latest.get(character_id)
