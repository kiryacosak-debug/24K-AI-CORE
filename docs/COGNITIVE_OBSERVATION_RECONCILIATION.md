# Cognitive observation reconciliation

`CognitiveObservationReconciler` consumes the PostgreSQL journal through bounded claims. It verifies the journal digest, tenant-scoped prediction/outcome identity, goal propositions, observed action trace, final symbolic state, and verification provenance. It persists a compact assessment result only while the worker still owns the fencing token.

Malformed or contradictory journal entries are moved to the dead state. Transient processing failures receive bounded exponential retry delays and become dead after the configured attempt limit. The worker does not execute plans, mutate policy, or train model weights. It produces an auditable feedback assessment for later calibration and reasoning stages.

The reconciler is exported from `core24k.cognition`. It is deliberately explicit: construct it with a PostgreSQL learning store and call `run_once(context=..., worker_id=...)` from a trusted background worker. It is not automatically started by the user-facing gateway.
