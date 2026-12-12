"""Authentication boundary contracts; concrete identity verification is provider-owned."""
from .session import (
    AuthenticationError,
    IdentityVerifier,
    PrincipalContext,
    TenantScope,
    VerifiedIdentity,
    authenticate_bearer_token,
    require_same_tenant,
)

__all__ = [
    "AuthenticationError", "IdentityVerifier", "PrincipalContext",
    "TenantScope", "VerifiedIdentity", "authenticate_bearer_token",
    "require_same_tenant",
]
