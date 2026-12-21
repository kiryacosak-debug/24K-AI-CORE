"""Canonical character references are immutable unless explicitly versioned."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ViewAngle(str, Enum):
    FRONT = "front"
    LEFT_PROFILE = "left_profile"
    RIGHT_PROFILE = "right_profile"
    LEFT_THREE_QUARTER = "left_three_quarter"
    RIGHT_THREE_QUARTER = "right_three_quarter"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class IdentityReference:
    reference_id: str
    character_id: str
    asset_uri: str
    view_angle: ViewAngle = ViewAngle.UNKNOWN
    quality_score: float | None = None
    canonical_version: int = 1
    rights_verified: bool = False
    rights_provenance: str = ""


class IdentityReferenceBank:
    def __init__(self) -> None:
        self._references: dict[str, IdentityReference] = {}

    def add(self, reference: IdentityReference) -> None:
        if not isinstance(reference, IdentityReference):
            raise TypeError("reference must be an IdentityReference")
        for name in ("reference_id", "character_id", "asset_uri"):
            value = getattr(reference, name)
            if not isinstance(value, str) or not value.strip() or len(value) > 2048:
                raise ValueError(f"{name} must be a bounded non-empty string")
        if type(reference.canonical_version) is not int or reference.canonical_version < 1:
            raise ValueError("canonical_version must be a positive integer")
        if type(reference.rights_verified) is not bool:
            raise ValueError("rights_verified must be boolean")
        if not isinstance(reference.rights_provenance, str) or len(reference.rights_provenance) > 2048:
            raise ValueError("rights_provenance must be a bounded string")
        if reference.rights_verified and not reference.rights_provenance.strip():
            raise PermissionError("verified reference rights require provenance")
        if reference.quality_score is not None and (type(reference.quality_score) not in (int, float) or not 0 <= reference.quality_score <= 1):
            raise ValueError("quality_score must be in [0,1]")
        if not isinstance(reference.view_angle, ViewAngle):
            raise ValueError("view_angle must be a ViewAngle")
        if reference.reference_id in self._references:
            raise ValueError("reference IDs are immutable; create a new versioned ID")
        self._references[reference.reference_id] = reference

    def get(self, reference_id: str) -> IdentityReference:
        try:
            return self._references[reference_id]
        except KeyError as exc:
            raise LookupError(f"unknown canonical identity reference: {reference_id}") from exc

    def all(self) -> tuple[IdentityReference, ...]:
        return tuple(self._references.values())

    def for_character(self, character_id: str) -> tuple[IdentityReference, ...]:
        return tuple(ref for ref in self._references.values() if ref.character_id == character_id)

    def accept_generated_reference(self, *_: object) -> None:
        raise PermissionError(
            "generated outputs cannot update canonical identity automatically; "
            "require human approval and a new canonical version"
        )
