"""Fail-closed session-to-principal boundary.

The CORE deliberately does not implement password storage, JWT signing, OAuth,
or a home-grown token verifier. A trusted provider adapter must verify the
credential (signature, issuer, audience, expiry, revocation) and return a
VerifiedIdentity. Never construct this object from request-body fields.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from core24k.profiles.access import ProfilePrincipal


class AuthenticationError(PermissionError):
    """Missing, invalid, expired, or incomplete authentication."""


@dataclass(frozen=True)
class VerifiedIdentity:
    subject: str
    issuer: str
    audience: str
    expires_at: int
    is_admin: bool = False

    def __post_init__(self) -> None:
        if not self.subject.strip():
            raise ValueError("verified subject must be non-empty")
        if not self.issuer.strip() or not self.audience.strip():
            raise ValueError("verified issuer and audience are required")
        if self.expires_at <= 0:
            raise ValueError("expires_at must be a positive Unix timestamp")


class IdentityVerifier(Protocol):
    """Adapter implemented by a vetted OIDC/session provider integration."""

    def verify(self, bearer_token: str) -> VerifiedIdentity:
        """Verify token cryptography and claims, raising on any failure."""
        ...


@dataclass(frozen=True)
class TenantScope:
    tenant_id: str

    def __post_init__(self) -> None:
        if not self.tenant_id.strip():
            raise ValueError("tenant scope must be non-empty")


@dataclass(frozen=True)
class PrincipalContext:
    principal: ProfilePrincipal
    tenant: TenantScope
    issuer: str
    audience: str
    expires_at: int


def authenticate_bearer_token(
    authorization_header: str | None,
    verifier: IdentityVerifier,
    *,
    expected_issuer: str,
    expected_audience: str,
) -> PrincipalContext:
    """Verify bearer token and derive tenant solely from its verified subject."""
    if not authorization_header:
        raise AuthenticationError("authentication required")
    scheme, separator, token = authorization_header.partition(" ")
    if not separator or scheme.lower() != "bearer" or not token.strip():
        raise AuthenticationError("a valid Bearer credential is required")
    try:
        identity = verifier.verify(token.strip())
    except Exception as exc:
        raise AuthenticationError("credential verification failed") from exc
    if identity.issuer != expected_issuer:
        raise AuthenticationError("unexpected token issuer")
    if identity.audience != expected_audience:
        raise AuthenticationError("unexpected token audience")
    # subject is the verified provider identity; clients cannot override it.
    return PrincipalContext(
        principal=ProfilePrincipal(user_id=identity.subject, is_admin=identity.is_admin),
        tenant=TenantScope(tenant_id=identity.subject),
        issuer=identity.issuer,
        audience=identity.audience,
        expires_at=identity.expires_at,
    )


def require_same_tenant(resource_tenant_id: str, context: PrincipalContext) -> None:
    """Fail closed before reading or mutating any tenant-owned resource."""
    if not resource_tenant_id or resource_tenant_id != context.tenant.tenant_id:
        raise AuthenticationError("resource is outside the authenticated tenant")
