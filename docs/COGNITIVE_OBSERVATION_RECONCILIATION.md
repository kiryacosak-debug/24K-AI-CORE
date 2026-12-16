# Cognitive observation reconciliation

`CognitiveObservationReconciler` consumes the PostgreSQL journal through bounded claims. It verifies the journal digest, tenant-scoped prediction/outcome identity, goal propositions, observed action trace, final symbolic state, and verification provenance. It persists a compact assessment result only while the worker still owns the fencing token.

Malformed or contradictory journal entries are moved to the dead state. Transient processing failures receive bounded exponential retry delays and become dead after the configured attempt limit. The worker does not execute plans, mutate policy, or train model weights. It produces an auditable feedback assessment for later calibration and reasoning stages.

The reconciler is exported from `core24k.cognition`. It is deliberately explicit: construct it with a PostgreSQL learning store and call `run_once(context=..., worker_id=...)` from a trusted background worker. It is not automatically started by the user-facing gateway.


## Tenant-safe forecast revision tracking

The PostgreSQL forecast adapter tracks optimistic revisions by tenant, not as one adapter-wide scalar. A shared adapter instance can therefore load and save snapshots for multiple authenticated tenants without one tenant's revision overwriting another's local revision cursor. Concurrent writers for the same tenant still use compare-and-swap and must reload after a revision conflict; the adapter does not silently merge competing snapshots.


## Reconciled feedback to forecast calibration

Plan observations written through `append_plan_observation` carry the numeric observed value and bounded error reason in the same digest-protected journal payload as the execution trace. The online cycle deliberately does not calibrate these PostgreSQL-backed observations at write time; it waits for the reconciliation worker.

Construct the worker with the tenant's PostgreSQL feedback store and pass the same tenant-bound cycle calibrator to `run_once`:

```python
reconciler = CognitiveObservationReconciler(system.feedback_store)
reconciler.run_once(
    context=context,
    worker_id="cognitive-reconciler-1",
    forecast_calibrator=system.cycle.forecast_calibrator,
)
```

Only a reconciled outcome whose canonical ledger record is verified, has provenance, and includes a numeric observed value can update calibration. Unverified or incomplete observations are recorded as reconciled but do not alter forecast history. The calibrator records a completed forecast ID in its durable tenant snapshot; retries after a worker crash return the existing records rather than applying the same outcome again. A stale writer refreshes after a tenant revision conflict before retrying, preserving the PostgreSQL compare-and-swap boundary. SQLite/non-journal adapters retain their existing synchronous feedback path.
