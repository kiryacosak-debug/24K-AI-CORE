# Durable canonical identity references

Migration: `0030_identity_references.sql`.

`PostgresIdentityReferenceBank` persists tenant-scoped reference metadata
and provides a context-bound adapter matching the existing identity bank API.
Reference metadata is append-only and protected by PostgreSQL RLS. A
reference's asset bytes are not stored in this table: `asset_uri` must point
to an asset managed by the tenant-authorized asset store, and every asset
load must independently enforce tenant ownership and provenance.

The durable profile registry and reference bank must be bound to the same
verified `PrincipalContext` and constructed around the same tenant-scoped
reference bank when validating profile creation or loading canonical assets.
Apply migration 0030 after 0029.
