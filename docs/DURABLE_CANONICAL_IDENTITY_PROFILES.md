# Durable canonical identity profiles

Migration: `0029_character_identity_profiles.sql`.

`PostgresCharacterIdentityProfileRegistry` stores immutable, versioned
canonical face/pose/body profiles under the authenticated tenant. Every
operation requires a verified `PrincipalContext`; tenant scope is derived
from that context and installed transaction-locally for PostgreSQL RLS.
No request-supplied tenant identifier is accepted.

The adapter implements the registry read surface used by image and video
conditioning (`get(character_id, version)`) with an explicit context
argument. Deployment composition must inject a context-bound adapter or
provide a thin resolver that supplies the verified context. Registration
requires the same context and validates face/pose references against the
tenant's `IdentityReferenceBank` before persistence.

Rows are append-only: database triggers reject UPDATE and DELETE, while the
composite primary key prevents duplicate versions. Version sequencing is
enforced by the primary key but callers must serialize concurrent profile
creation per character or handle unique-key conflicts and retry using the
next version. Assets referenced by a profile must remain available for the
lifetime of that profile; asset retention/deletion policy is a separate
deployment responsibility.

Apply migration 0029 after 0028. The adapter does not create database
connections, verify credentials, provision tenants, or migrate automatically.
