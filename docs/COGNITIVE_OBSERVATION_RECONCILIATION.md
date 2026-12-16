# Cognitive observation reconciliation

The PostgreSQL learning ledger writes each plan outcome and its canonical observation payload in one transaction. Migration 0025 upgrades the journal with a durable processing lifecycle:

- `pending` and `retry` rows become eligible when `available_at` is due.
- Workers claim rows using `FOR UPDATE SKIP LOCKED`, a bounded lease, and a random fencing token.
- Expired processing leases can be reclaimed by another worker; an old worker cannot complete or retry after its lease expires or token changes.
- Completion stores a JSON reconciliation result and marks the row `processed`.
- Retry stores only a bounded error code, applies a caller-supplied bounded delay, and moves exhausted rows to `dead`.
- Every query is tenant-scoped and installs the authenticated tenant setting before touching journal data.

The store exposes claim, lease extension, completion, and retry primitives. A higher-level reconciler can use these primitives without holding database locks while performing cognitive work. No model weights are trained or changed by journal processing; only explicit, verified feedback may feed later calibration or learning stages.
