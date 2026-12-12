# Controlled candidate promotion

The revision gate and promoter form two separate controls.

1. `evaluate_revision_candidate` must produce `ELIGIBLE` from independent
   held-out correction and retention test suites.
2. A human/operator supplies an explicit approval identity and approval ID.
3. The promotion request names the exact active version it was evaluated
   against, the candidate version, evaluation ID, and checkpoint SHA-256.
4. The promoter performs compare-and-swap against the active version. A stale
   candidate or concurrent promotion is rejected without changing the pointer.

The in-memory store is a reference/test implementation only. Production must
provide a durable transactional `ActiveVersionStore` (e.g. database row with
version predicate) and persist promotion records atomically with the pointer.

This module changes only a version pointer. It does not verify checkpoint bytes,
load weights, switch a live inference engine, deploy infrastructure, or claim
that a candidate is trained. The verified checkpoint loader and model registry
remain separate required steps before an actual runtime can serve a candidate.
A successful pointer promotion in the in-memory adapter is not production
deployment.
