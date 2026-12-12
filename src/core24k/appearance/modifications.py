"""Typed appearance-attribute contracts and reference-relative validation.

This module describes requested/observed attributes; it does not detect them
from pixels. A detector/segmenter must provide observations with provenance,
confidence and image-region geometry before these checks can be used.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isfinite
from typing import Sequence


class AttributeKind(str, Enum):
    PIERCING = "piercing"
    TATTOO = "tattoo"
    JEWELRY = "jewelry"
    REMOVABLE_ACCESSORY = "removable_accessory"
    SCAR = "scar"


class AttributeState(str, Enum):
    PRESERVE = "preserve"
    ADD = "add"
    REMOVE = "remove"
    MODIFY = "modify"
    IGNORE = "ignore"


class BodyLocation(str, Enum):
    LOWER_LIP = "lower_lip"
    UPPER_LIP = "upper_lip"
    TONGUE = "tongue"
    LEFT_EYEBROW = "left_eyebrow"
    RIGHT_EYEBROW = "right_eyebrow"
    LEFT_NOSTRIL = "left_nostril"
    RIGHT_NOSTRIL = "right_nostril"
    SEPTUM = "septum"
    EAR_LOBE = "ear_lobe"
    EAR_HELIX = "ear_helix"
    EAR_TRAGUS = "ear_tragus"
    NAVEL = "navel"
    OTHER = "other"


class AccessoryType(str, Enum):
    STUD = "stud"
    HOOP = "hoop"
    BARBELL = "barbell"
    LABRET = "labret"
    CHAIN = "chain"
    NECKLACE = "necklace"
    EARRING = "earring"
    RING = "ring"
    BRACELET = "bracelet"
    WATCH = "watch"
    OTHER = "other"


@dataclass(frozen=True)
class AppearanceAttribute:
    attribute_id: str
    kind: AttributeKind
    state: AttributeState
    location: str
    design: str = ""
    material: str = ""
    color: str = ""
    scale: str = ""
    reference_anchor: str = ""
    confidence: float = 1.0
    is_identity_marker: bool = False
    user_owned_reference: bool = False

    def __post_init__(self) -> None:
        if not self.attribute_id.strip():
            raise ValueError("attribute_id must be non-empty")
        if not self.location.strip():
            raise ValueError("location must be non-empty")
        if not isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be in [0,1]")
        if self.kind is AttributeKind.TATTOO and self.is_identity_marker:
            # Tattoos can be identity markers for a user's character, but must
            # never be silently inherited into unrelated character presets.
            if not self.user_owned_reference:
                raise ValueError("identity tattoos require an explicitly user-owned reference")


@dataclass(frozen=True)
class AppearancePolicy:
    preserve_unmentioned: bool = True
    allow_tattoos: bool = True
    allow_piercings: bool = True
    allow_removable_accessories: bool = True
    require_explicit_tattoo_request: bool = True
    identity_marker_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class AttributeValidation:
    accepted: bool
    failures: tuple[str, ...]
    warnings: tuple[str, ...]


def validate_attribute_request(
    attributes: Sequence[AppearanceAttribute],
    *,
    policy: AppearancePolicy = AppearancePolicy(),
) -> AttributeValidation:
    """Reject policy conflicts and duplicate IDs before conditioning/generation."""
    failures: list[str] = []
    warnings: list[str] = []
    seen: set[str] = set()
    for item in attributes:
        if item.attribute_id in seen:
            failures.append(f"duplicate appearance attribute id: {item.attribute_id}")
        seen.add(item.attribute_id)
        if item.kind is AttributeKind.TATTOO and not policy.allow_tattoos:
            failures.append(f"tattoos disabled by character policy: {item.attribute_id}")
        if item.kind is AttributeKind.PIERCING and not policy.allow_piercings:
            failures.append(f"piercings disabled by character policy: {item.attribute_id}")
        if item.kind in (AttributeKind.JEWELRY, AttributeKind.REMOVABLE_ACCESSORY) and not policy.allow_removable_accessories:
            failures.append(f"removable accessories disabled by character policy: {item.attribute_id}")
        if item.kind is AttributeKind.TATTOO and policy.require_explicit_tattoo_request and item.state is AttributeState.PRESERVE:
            warnings.append(f"tattoo preservation requires a confirmed reference: {item.attribute_id}")
        if item.is_identity_marker and item.attribute_id not in policy.identity_marker_ids:
            warnings.append(f"identity marker is not registered in this character profile: {item.attribute_id}")
        if item.state in (AttributeState.ADD, AttributeState.MODIFY) and not item.design:
            failures.append(f"design details required for add/modify: {item.attribute_id}")
        if item.state is AttributeState.PRESERVE and not item.reference_anchor:
            warnings.append(f"preservation has no image anchor: {item.attribute_id}")
    return AttributeValidation(not failures, tuple(failures), tuple(warnings))


def compare_attribute_inventory(
    expected: Sequence[AppearanceAttribute],
    observed: Sequence[AppearanceAttribute],
    *,
    confidence_floor: float = 0.70,
) -> AttributeValidation:
    """Compare declared appearance markers to detector-provided observations.

    Low-confidence observations are warnings, not proof that an attribute is
    absent. The function never infers a missing tattoo/piercing from silence.
    """
    if not isfinite(confidence_floor) or not 0 <= confidence_floor <= 1:
        raise ValueError("confidence_floor must be in [0,1]")
    failures: list[str] = []
    warnings: list[str] = []
    observed_by_id = {item.attribute_id: item for item in observed}
    if len(observed_by_id) != len(observed):
        failures.append("observed inventory contains duplicate attribute IDs")
    for item in expected:
        if item.state is not AttributeState.PRESERVE:
            continue
        found = observed_by_id.get(item.attribute_id)
        if found is None:
            warnings.append(f"preserved attribute not observed: {item.attribute_id}")
            continue
        if found.confidence < confidence_floor:
            warnings.append(f"preserved attribute observation is uncertain: {item.attribute_id}")
        elif (found.kind, found.location, found.design) != (item.kind, item.location, item.design):
            failures.append(f"preserved appearance attribute changed: {item.attribute_id}")
    return AttributeValidation(not failures, tuple(failures), tuple(warnings))
