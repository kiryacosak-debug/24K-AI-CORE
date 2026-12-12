# Durable Neural Memory

`PostgresNeuralMemoryRepository` is the durable PostgreSQL adapter for native associative memory.

- Memory keys and values are stored as fixed-width float32 byte arrays; no pickle or executable serialization is used.
- The append-only memory table is tenant-scoped with forced PostgreSQL row-level security.
- Reinforcement counters live separately and can be incremented without mutating stored vectors.
- Retrieval filters by the authenticated tenant before similarity scoring and uses deterministic tie-breaking.
- Rights must be verified before an entry can be constructed or stored.
- The repository does not store raw prompts, source text, images, face crops, or biometric source media.
- Empty retrieval results return zero memory slots; callers must omit memory tensors when passing them to the current cognitive model.
- Migration `0005_neural_memory.sql` must be applied by an authorized database migration role. Runtime credentials and a provisioned PostgreSQL service are not included in this repository.

This is durable storage infrastructure, not yet an automatically connected autobiographical learning loop. The caller must explicitly encode experiences, authorize them, and invoke persistence/retrieval.
