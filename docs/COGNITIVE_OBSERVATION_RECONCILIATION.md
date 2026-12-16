# Cognitive observation reconciliation

`CognitiveObservationReconciler` consumes the PostgreSQL journal through bounded claims. It verifies the journal digest, tenant-scoped prediction/outcome identity, goal propositions, observed action trace, final symbolic state, and verification provenance. It persists a compact assessment result only while the worker still owns the fencing token.

Malformed or contradictory journal entries are moved to the dead state. Transient processing failures receive bounded exponential retry delays and become dead after the configured attempt limit. The worker does not execute plans, mutate policy, or train model weights. It produces an auditable feedback assessment for later calibration and reasoning stages.

The reconciler is exported from `core24k.cognition`. It is deliberately explicit: construct it with a PostgreSQL learning store and call `run_once(context=..., worker_id=...)` from a trusted background worker. It is not automatically started by the user-facing gateway.


## Tenant-safe forecast revision tracking

The PostgreSQL forecast adapter tracks optimistic revisions by tenant, not as one adapter-wide scalar. A shared adapter instance can therefore load and save snapshots for multiple authenticated tenants without one tenant's revision overwriting another's local revision cursor. Concurrent writers for the same tenant still use compare-and-swap and must reload after a revision conflict; the adapter does not silently merge competing snapshots.
