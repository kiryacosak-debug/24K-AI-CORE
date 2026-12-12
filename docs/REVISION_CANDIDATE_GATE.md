# Revision candidate promotion gate

The revision gate evaluates an already-trained candidate using two independent
held-out test suites:

1. The correction benchmark must improve by at least the configured threshold.
2. A separate retention benchmark must remain within configured regression
   tolerances.
3. Per-task regression limits apply to both suites; a strong overall average
   cannot hide a severe regression in one task.
4. Missing suites, wrong split labels, empty test results, malformed metrics,
   or non-finite values fail closed as insufficient evidence.

The gate returns ELIGIBLE, REJECTED, or INSUFFICIENT_EVIDENCE with explicit
reasons and metric deltas. It does not activate a checkpoint, alter weights,
accept a reasoning revision, or deploy a model. Promotion remains a separate
explicit decision. Thresholds are engineering defaults and must be calibrated
against a sufficiently large, representative, rights-cleared evaluation set.
