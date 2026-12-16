"""Fail-closed ownership and visibility rules for character profiles.

This is a domain authorization layer, not an authentication system or database.
The application must construct ProfilePrincipal only from a verified session
and must apply these checks on every read/write path (including exports).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable


class ProfileVisibility(str, Enum):
    PRIVATE = "private"
    PUBLIC = "public"


@dataclass(frozen=True)
class ProfilePrincipal:
    user_id: str
    is_admin: bool = False

    def __post_init__(self) -> None:
        if not self.user_id.strip():
            raise ValueError("authenticated principal requires a non-empty user_id")


@dataclass(frozen=True)
class ProfileRecord:
    profile_id: str
    owner_id: str | None
    visibility: ProfileVisibility
    is_system_template: bool = False
    display_name: str = ""

    def __post_init__(self) -> None:
        if not self.profile_id.strip():
            raise ValueError("profile_id must be non-empty")
        if self.is_system_template:
            if self.owner_id is not None or self.visibility is not ProfileVisibility.PUBLIC:
                raise ValueError("system templates must be ownerless and public")
        elif self.owner_id is None or not self.owner_id.strip():
            raise ValueError("user profiles must have an owner")
        if self.visibility is ProfileVisibility.PRIVATE and self.is_system_template:
            raise ValueError("system templates cannot be private")


class ProfileAccessError(PermissionError):
    """Raised when a principal attempts an unauthorized profile operation."""


def can_read_profile(profile: ProfileRecord, principal: ProfilePrincipal) -> bool:
    if principal.is_admin:
        return True
    if profile.is_system_template or profile.visibility is ProfileVisibility.PUBLIC:
        return True
    return profile.owner_id == principal.user_id


def can_update_profile(profile: ProfileRecord, principal: ProfilePrincipal) -> bool:
    if profile.is_system_template:
        return principal.is_admin
    return principal.is_admin or profile.owner_id == principal.user_id


def can_delete_profile(profile: ProfileRecord, principal: ProfilePrincipal) -> bool:
    # System presets are immutable through ordinary profile CRUD.
    if profile.is_system_template:
        return False
    return principal.is_admin or profile.owner_id == principal.user_id


def list_visible_profiles(
    profiles: Iterable[ProfileRecord], principal: ProfilePrincipal
) -> tuple[ProfileRecord, ...]:
    """Return only public templates/public profiles and the caller's own private profiles."""
    return tuple(profile for profile in profiles if can_read_profile(profile, principal))


def require_read_access(profile: ProfileRecord, principal: ProfilePrincipal) -> None:
    if not can_read_profile(profile, principal):
        raise ProfileAccessError("profile is private or unavailable")


def require_write_access(profile: ProfileRecord, principal: ProfilePrincipal) -> None:
    if not can_update_profile(profile, principal):
        raise ProfileAccessError("profile is not writable by this account")
