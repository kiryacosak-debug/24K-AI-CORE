# PostgreSQL migration order

Apply migrations in strict numeric order from `0001` through the latest migration
required by the enabled modules. Do not apply a later migration while skipping
an earlier dependency. Back up the database and use the deployment's migration
role; runtime application roles should not own schema objects.

## Optional module prerequisites

| Migration | Module | Notes |
|---|---|---|
| `0029_character_identity_profiles.sql` | Canonical character identity profiles | Immutable versioned snapshots |
| `0030_identity_references.sql` | Canonical face/pose references | Tenant-scoped private asset references |
| `0031_identity_reference_rights.sql` | Identity rights attestation | Required before canonical references can condition generation |
| `0032_native_media_asset_kinds.sql` | Native media assets | Typed private media records |
| `0033_private_audio_input_assets.sql` | Audio input | Rights-attested private audio |
| `0034_tool_audit_ledger.sql` | Safe tool execution | Required before using the PostgreSQL audit sink |
| `0035_provenance_memory_rls_immutability.sql` | Source/provenance memory | Forced tenant RLS and append-only rows |
| `0036_learning_run_scheduler.sql` | Cognitive learning operations | Idempotent run ledger and fenced leases |
| `0037_verified_episodic_memory.sql` | Verified episodic memory | Forced tenant RLS and immutable episode history |
| `0038_character_profiles.sql` | User character profiles | Tenant-scoped profile CRUD; system templates remain code-owned |
| `0039_dense_memory_vectors.sql` | Dense memory retrieval | Requires the PostgreSQL `vector` extension / pgvector; HNSW index dimension is bounded to 2,000 |
| `0040_pose_sequence_assets.sql` | Temporal video pose references | Adds a private, rights-attested MP4 pose-sequence asset kind; requires the existing private asset storage schema |
| `0041_tool_scopes_and_approvals.sql` | Safe tool authorization | Tenant-scoped permission grants and one-use approval tokens |
| `0042_tool_approval_argument_binding.sql` | Exact tool approval | Binds each approval to the canonical JSON argument digest and revokes legacy unbound tokens |

## Deployment notes

- The application does not run schema migrations automatically.
- Apply all required migrations before enabling their corresponding adapters.
- Configure tenant RLS settings in every database transaction through the authenticated adapters.
- Keep schema migration privileges separate from runtime roles.
- The dense-memory encoder, model fingerprint and dimension must match the values used to index and query vectors.
- The migrations do not provision authentication, object storage, trained checkpoints, extractors, or sandbox infrastructure.


## Managed migration runner

Install the PostgreSQL extra and use the explicit migration command from the
repository root:

```bash
pip install -e ".[postgres]"
24k-core-migrate
24k-core-migrate --apply
```

The first invocation prints the ordered plan and does not open a database
connection. The second requires `CORE_DATABASE_URL` to point to a dedicated
privileged migration role (never the application runtime role). The runner
takes a PostgreSQL advisory lock, applies each migration and its SHA-256 ledger
record atomically, skips already-applied files only when their checksums match,
and refuses edited historical migrations. By default it omits optional
`0040_pose_sequence_assets.sql`; pass `--include-pose-sequences` when the
temporal pose-sequence feature is being enabled. The runner does not provision
OIDC, S3 buckets, relay/scheduler roles, model artifacts or GPU capacity.


The append-only trigger function definitions in migrations 0002 and 0039 use
valid PostgreSQL dollar-quoted bodies. These source corrections are included
in the current migration checksums; do not apply earlier copies of those files.
