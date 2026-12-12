from dataclasses import dataclass

import pytest

from core24k.auth import (
    AuthenticationError,
    VerifiedIdentity,
    authenticate_bearer_token,
    require_same_tenant,
)


@dataclass
class FakeVerifier:
    identity: VerifiedIdentity | None = None
    fail: bool = False

    def verify(self, bearer_token: str) -> VerifiedIdentity:
        if self.fail or self.identity is None or bearer_token != "valid-token":
            raise ValueError("invalid credential")
        return self.identity


@pytest.fixture
def identity():
    return VerifiedIdentity(
        subject="account-123",
        issuer="https://identity.example.test",
        audience="24k-ai-core",
        expires_at=2_000_000_000,
        is_admin=False,
    )


def test_principal_and_tenant_come_from_verified_subject(identity):
    context = authenticate_bearer_token(
        "Bearer valid-token",
        FakeVerifier(identity),
        expected_issuer=identity.issuer,
        expected_audience=identity.audience,
    )
    assert context.principal.user_id == "account-123"
    assert context.tenant.tenant_id == "account-123"


@pytest.mark.parametrize("header", [None, "", "Basic abc", "Bearer", "Bearer "])
def test_missing_or_malformed_authorization_is_rejected(header, identity):
    with pytest.raises(AuthenticationError):
        authenticate_bearer_token(
            header, FakeVerifier(identity),
            expected_issuer=identity.issuer,
            expected_audience=identity.audience,
        )


def test_invalid_token_is_rejected(identity):
    with pytest.raises(AuthenticationError):
        authenticate_bearer_token(
            "Bearer bad-token", FakeVerifier(identity),
            expected_issuer=identity.issuer,
            expected_audience=identity.audience,
        )


def test_wrong_issuer_or_audience_is_rejected(identity):
    verifier = FakeVerifier(identity)
    with pytest.raises(AuthenticationError):
        authenticate_bearer_token(
            "Bearer valid-token", verifier,
            expected_issuer="https://attacker.example",
            expected_audience=identity.audience,
        )
    with pytest.raises(AuthenticationError):
        authenticate_bearer_token(
            "Bearer valid-token", verifier,
            expected_issuer=identity.issuer,
            expected_audience="other-app",
        )


def test_tenant_scope_cannot_be_overridden_by_request_data(identity):
    context = authenticate_bearer_token(
        "Bearer valid-token", FakeVerifier(identity),
        expected_issuer=identity.issuer,
        expected_audience=identity.audience,
    )
    require_same_tenant("account-123", context)
    with pytest.raises(AuthenticationError):
        require_same_tenant("victim-account", context)


def test_empty_verified_subject_is_rejected():
    with pytest.raises(ValueError):
        VerifiedIdentity("", "issuer", "audience", 2_000_000_000)
