# Native neural associative memory

The cognitive transformer now has an optional differentiable content-addressed memory read. The caller supplies a batch of memory key/value vectors and an optional validity mask. The model projects its current state into a query, scores the memory keys, reads a weighted value, and fuses that read into the state used by value and action heads. The language token head remains unchanged when no memory is supplied.

`TenantNeuralMemoryStore` provides a separate append-only CPU store. It verifies usage rights, enforces tenant isolation before similarity ranking, rejects duplicate IDs and invalid vectors, and returns top-k key/value tensors ready for the model. The memory bank stores detached vectors; gradients update the model's reader projections and fusion gate, not stored historical records.

This is a working associative retrieval mechanism, not human-like autobiographical understanding. Memory content quality depends on how entries are encoded, rights-cleared, selected and evaluated. The in-process store is not a durable multi-user production database; persistence must use the existing tenant-scoped storage layer.
