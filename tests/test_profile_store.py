from dataclasses import replace

import pytest

from core24k.auth import VerifiedIdentity, authenticate_bearer_token
from core24k.profiles import ProfileAccessError, ProfileRecord, ProfileVisibility
from core24k.profiles.store import InMemoryProfileRepository


class Verifier:
    def __init__(self, subject):
        self.subject = subject

    def verify(self, token):
        if token != self.subject:
            raise ValueError("bad token")
        return VerifiedIdentity(self.subject, "issuer", "audience", 2_000_000_000)


def context(subject):
    return authenticate_bearer_token(
        f"Bearer {subject}", Verifier(subject),
        expected_issuer="issuer", expected_audience="audience",
    )


def test_create_list_and_read_are_tenant_scoped():
    repo = InMemoryProfileRepository()
    a, b = context("account-a"), context("account-b")
    profile = ProfileRecord("a-character", "account-a", ProfileVisibility.PRIVATE)
    repo.create(profile, a)
    assert [p.profile_id for p in repo.list_for(a)] == ["a-character"]
    assert repo.list_for(b) == ()
    with pytest.raises(ProfileAccessError):
        repo.get("a-character", b)


def test_user_cannot_create_profile_for_another_owner():
    repo = InMemoryProfileRepository()
    with pytest.raises(ProfileAccessError):
        repo.create(ProfileRecord("forged", "victim", ProfileVisibility.PRIVATE), context("attacker"))


def test_update_and_delete_only_by_owner():
    repo = InMemoryProfileRepository()
    owner, stranger = context("owner"), context("stranger")
    repo.create(ProfileRecord("owned", "owner", ProfileVisibility.PRIVATE, display_name="Old"), owner)
    with pytest.raises(ProfileAccessError):
        repo.update(ProfileRecord("owned", "owner", ProfileVisibility.PRIVATE, display_name="Hijack"), stranger)
    updated = repo.update(ProfileRecord("owned", "owner", ProfileVisibility.PUBLIC, display_name="New"), owner)
    assert updated.display_name == "New"
    repo.delete("owned", owner)
    assert repo.list_for(owner) == ()


def test_owner_cannot_transfer_profile_by_update():
    repo = InMemoryProfileRepository()
    owner = context("owner")
    repo.create(ProfileRecord("owned", "owner", ProfileVisibility.PRIVATE), owner)
    with pytest.raises(ProfileAccessError):
        repo.update(ProfileRecord("owned", "other", ProfileVisibility.PRIVATE), owner)


def test_system_templates_are_visible_but_immutable():
    template = ProfileRecord("generic", None, ProfileVisibility.PUBLIC, is_system_template=True)
    repo = InMemoryProfileRepository((template,))
    user = context("user")
    assert repo.get("generic", user) == template
    with pytest.raises(ProfileAccessError):
        repo.delete("generic", user)
    with pytest.raises(ProfileAccessError):
        repo.create(template, user)


def test_public_user_profile_is_visible_to_other_tenant_but_not_editable():
    repo = InMemoryProfileRepository()
    owner, visitor = context("owner"), context("visitor")
    public = ProfileRecord("public-style", "owner", ProfileVisibility.PUBLIC)
    repo.create(public, owner)
    assert repo.get("public-style", visitor) == public
    with pytest.raises(ProfileAccessError):
        repo.update(replace(public, display_name="changed"), visitor)
