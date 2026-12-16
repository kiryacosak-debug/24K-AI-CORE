# Native memory consolidation

The associative store now has a deterministic, tenant-scoped consolidation policy.

## Signals

A candidate is scored from:
- salience (35%),
- confidence (25%),
- repeated support (20%, saturating),
- recency (20%, exponential half-life).

Only candidates with explicitly verified usage rights can enter consolidation. Protected memories bypass the score threshold, but not the rights check.

## Outcomes

- **Retained**: a unique candidate meets the threshold and is inserted into the tenant's in-process neural memory store.
- **Reinforced**: a near-duplicate within the same tenant increments a process-local support counter for the existing entry. Stored key/value vectors are not overwritten.
- **Deferred**: a unique candidate below threshold is not inserted.

Similarity checks only inspect entries belonging to the candidate's tenant. Identical vectors in another tenant cannot cause a merge.

## Current limitations

This is a policy primitive, not autonomous autobiographical learning. Candidate salience, confidence, support count, and vectors must be supplied by a trusted upstream experience pipeline. Reinforcement counters and the neural store are process-local and are not durable across restarts. No memory is deleted or evicted. Durable consolidation, provenance audit, and learned experience encoding remain later integration work.
