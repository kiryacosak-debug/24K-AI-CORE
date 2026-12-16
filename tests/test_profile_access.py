import pytest

from core24k.profiles import (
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


@pytest.fixture
def profiles():
    return (
        ProfileRecord("kara", "studio-owner", ProfileVisibility.PRIVATE, display_name="Kara Gold"),
        ProfileRecord("sierra", "studio-owner", ProfileVisibility.PRIVATE, display_name="Sierra Dark"),
        ProfileRecord("generic-portrait", None, ProfileVisibility.PUBLIC, is_system_template=True),
        ProfileRecord("user-a-oc", "user-a", ProfileVisibility.PRIVATE, display_name="My character"),
        ProfileRecord("public-style", "user-b", ProfileVisibility.PUBLIC, display_name="Public style"),
    )


def test_public_user_never_sees_private_kara_or_sierra(profiles):
    user = ProfilePrincipal("user-a")
    visible_ids = {item.profile_id for item in list_visible_profiles(profiles, user)}
    assert visible_ids == {"generic-portrait", "user-a-oc", "public-style"}
    assert "kara" not in visible_ids
    assert "sierra" not in visible_ids


def test_owner_can_read_own_private_profiles(profiles):
    owner = ProfilePrincipal("studio-owner")
    visible_ids = {item.profile_id for item in list_visible_profiles(profiles, owner)}
    assert {"kara", "sierra"} <= visible_ids


def test_private_profile_cannot_be_opened_by_other_user(profiles):
    user = ProfilePrincipal("user-a")
    with pytest.raises(ProfileAccessError):
        require_read_access(profiles[0], user)


def test_user_cannot_modify_or_delete_another_users_private_profile(profiles):
    user = ProfilePrincipal("user-a")
    assert not can_update_profile(profiles[0], user)
    assert not can_delete_profile(profiles[0], user)
    with pytest.raises(ProfileAccessError):
        require_write_access(profiles[0], user)


def test_owner_can_manage_own_profile_but_not_system_template(profiles):
    owner = ProfilePrincipal("user-a")
    assert can_update_profile(profiles[3], owner)
    assert can_delete_profile(profiles[3], owner)
    assert not can_update_profile(profiles[2], owner)
    assert not can_delete_profile(profiles[2], owner)


def test_public_profiles_are_readable_but_not_mutable_by_non_owner(profiles):
    user = ProfilePrincipal("user-a")
    assert can_read_profile(profiles[4], user)
    assert not can_update_profile(profiles[4], user)


def test_admin_can_read_and_update_private_profiles_but_system_delete_is_blocked(profiles):
    admin = ProfilePrincipal("moderator", is_admin=True)
    assert can_read_profile(profiles[0], admin)
    assert can_update_profile(profiles[0], admin)
    assert not can_delete_profile(profiles[2], admin)


def test_empty_principal_is_rejected():
    with pytest.raises(ValueError):
        ProfilePrincipal("")


def test_system_template_must_be_public_and_ownerless():
    with pytest.raises(ValueError):
        ProfileRecord("bad", "someone", ProfileVisibility.PRIVATE, is_system_template=True)
