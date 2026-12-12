# Persistent Cognitive Model Version Registry

The cognitive version registry is separate from the in-memory runtime registry.
It stores immutable, tenant-scoped metadata for a candidate only after the
controlled promotion function reports success and the active candidate's
actual state hash matches the promotion result.

Each version records architecture identity, checkpoint SHA-256, private
artifact storage reference, baseline and candidate held-out metrics, and the
two model-state hashes. The checkpoint itself remains in private artifact
storage and must still pass `VerifiedCheckpointLoader` before it is loaded.

Activation updates one tenant/model pointer transactionally and appends an
immutable activation event. Rollback points the active pointer to an earlier
approved version; it does not overwrite or delete any version. PostgreSQL RLS
isolates tenants. The in-memory implementation is for tests only.

Migration: `0005_cognitive_model_registry.sql`.

This is durable version and activation metadata, not yet a production model
serving deployment. A live PostgreSQL database and private artifact bucket
must be provisioned and configured before the persistent adapter can be used
in production.
