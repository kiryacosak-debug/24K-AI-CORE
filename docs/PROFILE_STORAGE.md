# Tenant-scoped profile storage

`ProfileRepository` defines list/get/create/update/delete operations that accept
a verified `PrincipalContext`, not a caller-supplied tenant ID. The in-memory
adapter is a test/reference implementation only.

A production database adapter must:
- Include tenant predicates in SQL/ORM queries, not filter after fetching.
- Enforce owner and visibility constraints on every CRUD path.
- Use database row-level security as defense in depth.
- Keep system templates in a separate trusted namespace/table.
- Apply the same tenant scope to reference images, generated outputs, jobs,
  caches, exports, and audit records.
- Never allow updates to transfer ownership or let ordinary users mutate system templates.

The reference adapter does not provide durable storage, concurrency guarantees
across processes, encryption, or object-storage isolation. Do not deploy it as
the production persistence layer.
