# Persistent associative memory integration

`PersistentAssociativeMemory` binds retention and deduplication to
`PostgresNeuralMemoryRepository` and an authenticated `PrincipalContext`.
It never falls back to process-local storage.

- Unique experiences are persisted only after rights verification and the
  configured retention threshold (or explicit protected status).
- Near-duplicates increment a durable support counter without overwriting
  original vectors.
- Retrieval is tenant-scoped and returns `memory_keys`, `memory_values`,
  and `memory_mask` for `NativeCognitiveCore.forward`.
- Empty memory returns `None`; callers omit all three model arguments.

`CognitiveCycle` accepts this service as `associative_memory` and exposes
`consolidate_memory`, `retrieve_memory`, and `memory_model_inputs`.

Boundary: this is the durable storage/policy bridge, not yet an automatic
experience encoder. A caller must supply a rights-verified `MemoryCandidate`
and a query vector in the model's configured width. A native encoder that
creates these vectors from accepted text/multimodal experiences remains a
separate stage. Migration `0005_neural_memory.sql` must be applied to a
configured PostgreSQL database before production use; CI test doubles do not
prove live database deployment.
