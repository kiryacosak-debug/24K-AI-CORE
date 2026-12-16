from dataclasses import replace

import pytest

from core24k.audit.events import AuditEventDraft, AuditLogError, InMemoryAuditRepository
from core24k.auth.session import PrincipalContext, TenantScope
from core24k.profiles.access import ProfilePrincipal


def context(subject="account-1"):
    return PrincipalContext(
        principal=ProfilePrincipal(subject),
        tenant=TenantScope(subject),
        issuer="issuer",
        audience="audience",
        expires_at=2_000_000_000,
    )


def draft(context_value, *, resource_id="asset-1", action="asset.uploaded", digest="a" * 64):
    return AuditEventDraft(
        tenant_id=context_value.tenant.tenant_id,
        actor_subject=context_value.principal.user_id,
        action=action,
        resource_type="asset",
        resource_id=resource_id,
        metadata={"content_sha256": digest, "media_type": "image/png", "byte_size": 1024},
    )


def test_append_creates_hash_chained_events_and_incrementing_resource_versions():
    repository = InMemoryAuditRepository()
    first = repository.append(draft(context()), context())
    second = repository.append(
        draft(context(), action="asset.replaced", digest="b" * 64), context()
    )
    assert first.sequence == 1
    assert second.sequence == 2
    assert first.resource_version == 1
    assert second.resource_version == 2
    assert second.previous_hash == first.event_hash
    assert repository.verify_chain(context())
    versions = repository.versions_for_resource("asset", "asset-1", context())
    assert [version.version for version in versions] == [1, 2]


def test_events_are_isolated_between_tenants():
    repository = InMemoryAuditRepository()
    repository.append(draft(context()), context())
    assert repository.list_for_resource("asset", "asset-1", context("account-2")) == ()
    assert repository.verify_chain(context("account-2"))


def test_rejects_actor_impersonation_and_cross_tenant_event():
    repository = InMemoryAuditRepository()
    with pytest.raises(AuditLogError):
        repository.append(
            replace(draft(context()), actor_subject="someone-else"), context()
        )
    with pytest.raises(PermissionError):
        repository.append(
            replace(draft(context()), tenant_id="other-tenant"), context()
        )


def test_rejects_prompts_tokens_urls_and_other_unapproved_metadata():
    repository = InMemoryAuditRepository()
    invalid = replace(
        draft(context()),
        metadata={"prompt": "private prompt", "access_token": "secret"},
    )
    with pytest.raises(ValueError):
        repository.append(invalid, context())


def test_detects_tampering_in_memory_chain():
    repository = InMemoryAuditRepository()
    event = repository.append(draft(context()), context())
    repository._events["account-1"][0] = replace(event, action="asset.deleted")
    assert not repository.verify_chain(context())


def test_same_resource_versions_are_independent_from_other_resources():
    repository = InMemoryAuditRepository()
    one = repository.append(draft(context(), resource_id="asset-a"), context())
    two = repository.append(draft(context(), resource_id="asset-b"), context())
    three = repository.append(draft(context(), resource_id="asset-a"), context())
    assert (one.resource_version, two.resource_version, three.resource_version) == (1, 1, 2)
