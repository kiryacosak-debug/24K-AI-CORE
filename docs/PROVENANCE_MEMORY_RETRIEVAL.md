# Provenance-aware retrieval and repeated-error tracking

The retrieval layer adds two deterministic primitives:

- `ProvenanceMemory` stores tenant-scoped text memories with source, license,
  rights verification, provenance, timestamp, type, tags, confidence, and a
  content SHA-256.
- `retrieve` performs lexical overlap ranking with a small tag boost. Results
  are restricted to the requested tenant and can be filtered by memory type.
  This is not vector search, learned retrieval, or a language model.
- `RepeatedErrorTracker` groups normalized error signatures within one
  tenant, retaining observation IDs and first/last timestamps. A repeated
  signature is a signal for review, not proof of a shared root cause.

The current implementation is in-process and append-only. It does not survive
process restarts, provide distributed transactions, or replace PostgreSQL
tenant isolation. A production adapter must preserve tenant filtering at the
storage boundary, enforce authenticated tenant identity, and retain provenance.
No model weights are updated by storing or retrieving a memory.
