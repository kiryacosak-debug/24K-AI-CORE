"""Profile ownership and visibility policies."""
from .postgres import PostgresProfileRepository
from .access import (
    ProfileAccessError,
    ProfilePrincipal,
    ProfileRecord,
    ProfileVisibility,
    can_delete_profile,
    can_read_profile,
    can_update_profile,
    list_visible_profiles,
    require_read_access,
    require_write_access,
)

__all__ = [
    "PostgresProfileRepository", "ProfileAccessError", "ProfilePrincipal", "ProfileRecord",
    "ProfileVisibility", "can_delete_profile", "can_read_profile",
    "can_update_profile", "list_visible_profiles",
    "require_read_access", "require_write_access",
]
