# PostgreSQL persistence and row-level security

Migration: `migrations/postgres/0001_tenant_storage.sql`.

## Data separation

- `core_profiles`: tenant-owned character profiles. Private rows are visible only to their tenant; public profile metadata is readable across tenants.
- `core_profile_assets`: face/pose/body reference objects. Always private to the owning tenant, even if profile metadata is public.
- `core_generation_jobs`: prompts, job state and result object keys, scoped to the owning tenant.
- `core_system_templates`: separate trusted catalogue for generic public templates. Kara and Sierra must never be inserted here.

## Transaction context

After validating the user's identity in trusted backend code, the backend must set the tenant context inside the same database transaction as the query:

```sql
BEGIN;
SELECT set_config('app.tenant_id', :verified_subject, true);
-- tenant-scoped statements execute here
COMMIT;
```

The value must come only from the verified authentication context, never from request JSON, URL parameters, or a browser-supplied tenant header. Use parameterized SQL. Do not reuse a connection with tenant context outside its transaction.

## Runtime database role requirements

- The application role must not own the tables and must not have `BYPASSRLS`.
- Only a separate migration role may own/alter the schema.
- Never expose database credentials or a direct SQL endpoint to clients.
- Keep parameterized queries and strict input validation; a SQL injection that can execute arbitrary SQL as the runtime role can also attempt to change custom session settings.
- For stronger isolation against a compromised application role, use separate database roles/credentials per tenant or a database-side trusted identity-verification mechanism; a client-settable custom GUC alone is not a cryptographic identity boundary.
- Configure object storage as private; authorize every upload/download through the backend, check tenant ownership, use short-lived signed URLs, and avoid predictable object keys.

## Important validation boundary

The migration and static contract tests are committed as a PostgreSQL baseline. CI does not start a live PostgreSQL server, so these tests validate policy presence and intended constraints, not actual PostgreSQL execution or bypass resistance. Before production, run integration tests against the selected PostgreSQL version using the real non-owner application role and at least two tenant identities.
