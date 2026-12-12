# Persistent Cognitive Model Version Registry and Checkpoints

The cognitive version registry is separate from the image-engine registry.
A version is registered only after controlled promotion succeeds and the
candidate's current state dictionary still matches the evaluated candidate hash.

## Two independent integrity digests

- `candidate_sha256` hashes the in-memory model state dictionary.
- `checkpoint_sha256` hashes the serialized checkpoint bytes stored in the
  private object store.

`save_promoted_cognitive_checkpoint` serializes the approved native model,
writes it under a tenant-hashed `private/` namespace, computes the artifact
digest, and registers the version. If registration fails, it attempts to
remove the just-written object. It does not activate automatically.

`load_active_cognitive_checkpoint` retrieves the tenant's active version,
checks the artifact digest before deserialization, uses PyTorch's restricted
`weights_only=True` loader, validates architecture ID/revision/configuration,
checks every state tensor's name, shape, dtype and finite values, then loads
strictly and verifies the final state hash against the registry.

Activation and rollback are separate operations. Each updates the active
pointer transactionally and appends an immutable event. Rollback never
overwrites or deletes a checkpoint.

## PostgreSQL migration order

1. `0001_tenant_storage.sql`
2. `0002_audit_versions.sql`
3. `0003_generation_job_queue.sql`
4. `0004_transactional_outbox.sql`
5. `0005_neural_memory.sql`
6. `0006_model_active_versions.sql`
7. `0007_cognitive_model_registry.sql`

The registry uses PostgreSQL row-level security for tenant isolation.
Actor subjects are stored separately from tenant IDs; one tenant may contain
multiple authenticated users.

A live PostgreSQL database and private S3-compatible bucket still need to be
provisioned and configured before this persistent path is operational in
production. The in-memory stores are test adapters only.
