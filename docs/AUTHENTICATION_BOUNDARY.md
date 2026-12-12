# Authentication and tenant boundary

## Trust model

24K CORE does not implement its own password database, JWT issuer, OAuth server,
or cryptographic token verification. A production identity provider adapter
must validate token signature, allowed algorithm, issuer, audience, expiry,
not-before, and revocation/session status before returning `VerifiedIdentity`.

The CORE then derives both `ProfilePrincipal.user_id` and `TenantScope.tenant_id`
from the verified token subject. No tenant, owner, or admin authority is read
from request JSON, query parameters, or client-controlled headers.

## Required API request path

1. Extract the Bearer token from the Authorization header.
2. Call the configured, vetted `IdentityVerifier`.
3. Check expected issuer and audience.
4. Derive `PrincipalContext` from the verified subject.
5. Apply tenant-scoped database predicates in the query itself.
6. Apply profile visibility/ownership policy before returning a record.
7. Apply the same checks to image references, exports, generation jobs,
   cached results, and delete/update operations.

## Storage rule

Every tenant-owned row must carry a non-null `tenant_id`. Queries must include
`tenant_id = authenticated_context.tenant.tenant_id`; object-storage keys must
be namespaced by that tenant and must not be guessable public URLs. Database
row-level security is recommended as a second enforcement layer.

## Important implementation boundary

This commit supplies tested authentication contracts and tenant-scope checks.
It is **not** a live login system: no provider is configured, no token is issued
or cryptographically verified by this package, and no database/object storage
adapter or production API middleware exists yet. Do not expose private profiles
or user uploads in a public deployment until those integrations and isolation
tests are complete.
