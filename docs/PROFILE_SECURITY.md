# Profile ownership and public visibility

## Required separation

- **Private owner profiles:** only the owning account and authorized administrators can read them.
- **Public profiles:** readable by all authenticated/authorized application users; only the owner or an administrator can edit them.
- **System templates:** generic, ownerless, public templates. They are immutable through ordinary profile CRUD.
- **Kara Gold and Sierra Dark:** private profiles owned by the studio-owner account. They are not system templates and must never be seeded into the public template catalogue.

## Enforcement contract

`core24k.profiles.access` supplies fail-closed domain authorization:
- `list_visible_profiles` filters before returning a catalogue.
- `require_read_access` must run before fetching profile details, references, exports or generation context.
- `require_write_access` must run before profile changes.
- Delete policy is separate; system templates cannot be deleted through normal CRUD.

The API must derive `ProfilePrincipal` from a verified authentication session. Never accept `user_id`, `is_admin`, `owner_id`, or visibility authority from an untrusted request body. Every database query must be tenant-scoped; filtering only after loading a record is not a substitute for scoped queries.

## Important implementation boundary

This commit implements and tests the authorization policy only. It does **not** implement login, session verification, database row-level security, storage isolation, encryption, or API routes. Until those are connected, the project must not claim production-grade tenant isolation.

## Public launch rule

The public preset catalogue contains only generic system templates and profiles explicitly made public by their owners. Private owner presets (including Kara and Sierra) are never part of that catalogue.
