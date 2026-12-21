# Generation Job Engine

The queue separates a user's request from the worker that performs inference.

## Lifecycle

- \`queued\`: accepted and waiting for an available worker.
- \`running\`: atomically claimed by one worker with a random lease token and expiry.
- \`succeeded\`: worker stored a private result reference.
- \`failed\`: attempts exhausted.
- \`cancelled\`: cancelled before claim or after the active worker acknowledges cancellation.

Workers claim jobs with \`FOR UPDATE SKIP LOCKED\`. Leases prevent two workers from owning the same active job. A stale lease is requeued while attempts remain; the old lease token can no longer complete it. Heartbeats extend active leases. The core exposes deterministic capped exponential backoff (2 seconds by default, capped at 300 seconds); workers may choose a different bounded policy.

## Safety and privacy

- Every operation is scoped to the verified tenant and owner.
- Submission requires a bounded idempotency key; the same key and same request returns the original job, while a different request with the same key is rejected.
- Request payload is JSON-only and capped at 64 KiB; prompts are capped at 12,000 characters. Payloads remain private in the tenant-scoped database and must never be copied into application logs.
- Audit-style job events store status transitions and bounded reason codes only, not prompts, tokens, signed URLs, image bytes or biometric features.
- Results are opaque private asset identifiers, never URLs.
- A running cancellation is cooperative: the worker must check the flag and acknowledge it.

## Deployment boundary

\`InMemoryGenerationJobRepository\` is a test adapter only. \`PostgresGenerationJobRepository\` expects migrations 0001, 0002 and 0003 and a trusted psycopg connection factory. The runtime DB role must have tenant RLS enforcement and the necessary table permissions. No database, worker process, GPU, inference model or provider is provisioned by this commit. The queue is infrastructure for generation, not a generator itself.

Generation submission writes a resource-dispatch outbox record in the same SQLite transaction as the user-visible job and its queued event. The gateway may run `GenerationOutboxWorker`, which claims outbox rows with expiring dispatch leases and submits the immutable resource task to the configured durable scheduler. Delivery is at-least-once: the scheduler treats an identical request ID and task payload as the same submission, so a crash after scheduler acceptance but before outbox acknowledgement does not create duplicate work. Failed dispatches use bounded retry delays and eventually enter a dead state for operator review. Existing queued jobs are backfilled into the outbox when the repository initializes.

The same background worker also reconciles completed and failed scheduler tasks into the tenant-scoped generation history. It reads result references through the scheduler's tenant-scoped result API, updates the generation job and audit event transactionally, and marks the outbox row synchronized only after the user-visible state transition is persisted. A late worker result never overwrites an already terminal user-visible state.

This closes dispatch and status reconciliation when the outbox worker is configured. It does not make the user-visible generation-job repository multi-host: that repository is still SQLite. Object-store result verification, queue-age/lease monitoring, worker-side tenant ownership checks for uploaded reference assets, and cancellation propagation from the user-visible queue to the resource scheduler are still required.


## Worker adapter boundary

`GenerationWorker` invokes a backend registered for the job operation. The backend receives a lease-aware execution context with heartbeat and cancellation polling. Transient failures are retried with capped exponential backoff; permanent failures stop immediately. Provider exception text is never persisted—only a validated short error code is stored. The backend must upload output to private asset storage and return its opaque asset identifier. This adapter does not provide inference weights, GPU scheduling, or an active worker process.


## PostgreSQL generation-job repository

`PostgresGenerationJobRepository` implements the same user-facing repository
contract as the SQLite adapter. Pass it to `create_app(job_repository=...)`
or wrap it in `GenerationJobService` and pass `jobs=...`. SQLite remains the
default local-development adapter.

The PostgreSQL job insert, lifecycle event and resource-dispatch outbox record
are committed in one database transaction. Dispatch claims use
`FOR UPDATE SKIP LOCKED`, per-row lease tokens and bounded retries. The
resource outbox relay and result reconciler are implemented on the repository
contract used by the gateway.

Apply migrations through `0021_generation_event_actor_policy.sql` in order.
The repository accepts two connection factories:

- `connection_factory`: tenant-scoped application role; each operation sets
  `app.tenant_id` before reading or mutating user-visible job state.
- `outbox_connection_factory`: required only when running the cross-tenant
  resource relay/reconciler. It must use a dedicated internal service role
  permitted to process the outbox across tenants. Never expose this role to
  the gateway's user-facing request handlers or clients.

The gateway can receive the repository through dependency injection; it does
not create PostgreSQL credentials, pools or migrations implicitly. A deployment
is not multi-host-ready until migrations are applied, both connection factories
are configured with the intended roles, and the PostgreSQL repository is
actually supplied to the gateway. The SQLite default is still single-host.

This change provides durable PostgreSQL job state and a PostgreSQL-backed
resource outbox implementation. It does not by itself prove deployment,
runtime correctness, object-store result ownership, or end-to-end multi-host
operation; those require explicit deployment configuration and later
verification.


## PostgreSQL cognitive memory adapters

The native cognitive system can now persist semantic graph snapshots through
`PostgresSemanticMemoryStore` and bounded conversation working memory through
`PostgresConversationStore`. Supply `semantic_connection_factory` and
`conversation_connection_factory` to `NativeCognitiveSystem.with_postgres_memory`
to select these adapters. The existing SQLite adapters remain available for
local development.

Apply migrations `0022_cognitive_semantic_memory.sql` and
`0023_cognitive_conversation_memory.sql` before enabling these adapters.
Both tables enforce tenant row-level security and install the authenticated
tenant setting within each transaction. Conversation turns remain working
context, not verified facts or training examples.

The forecast calibration and learning-feedback ledger in this builder still
use SQLite via `forecast_database_path`; PostgreSQL persistence for those
components remains unfinished. Conversation and semantic PostgreSQL support
does not by itself establish a fully PostgreSQL-backed cognitive deployment.


## PostgreSQL forecast calibration and verified feedback

NativeCognitiveSystem.with_postgres_memory can select PostgreSQL persistence
for action-forecast calibration and the append-only prediction/outcome ledger.
Supply forecast_connection_factory and feedback_connection_factory; each must
use the tenant-scoped application role and psycopg-compatible transaction and
cursor context managers. forecast_database_path remains an optional SQLite
fallback. Apply migration 0024_cognitive_forecast_feedback.sql first.

Forecast calibration is stored as a tenant-scoped JSONB snapshot with an
optimistic revision check. Concurrent writers cannot silently overwrite one
another: a stale calibrator receives a revision-conflict error and must reload
the current state before continuing.
Prediction and outcome records use normalized append-only tables with tenant
RLS and a one-canonical-outcome constraint. Verified feedback informs
calibration and planning; it does not silently mutate model weights. Training
still requires the explicit rights-cleared corpus ingestion path.


## Atomic action-level feedback

Verified action-level prediction/outcome pairs are committed through the
feedback adapter's append_feedback operation when available. PostgreSQL and
SQLite adapters perform this pair in one transaction, so a failed outcome
write cannot leave an orphan prediction that blocks replay. The in-memory
learning ledger is updated only after the durable write succeeds. External
legacy adapters without append_feedback retain the two-call compatibility path.


## Pending plan recovery after process restart

The execution observer now rebuilds unfinished plan descriptors from pending
prediction records when its durable learning ledger is loaded. Plan records
include structured goal propositions alongside the legacy goal representation,
so a restarted process can validate a later observed action trace and final
symbolic state without needing the original in-memory GroundedPlan object.
Completed predictions are not rehydrated as pending work; unrelated ledger
entries are ignored.


## Atomic cognitive observation journal

PostgreSQL feedback persistence can record a plan outcome and its canonical
observation payload in one transaction. The tenant-scoped journal uses the
outcome ID as its idempotency key and stores a SHA-256 digest of the canonical
payload. Replaying the same observation is a no-op; reusing the ID with a
different payload is rejected. This closes the crash window between durable
outcome insertion and recording the observation for later reconciliation.

## Worker boundary validation

The worker validates its identity, optional targeted job ID and clock before
claiming work. Lease heartbeat and progress timestamps must be finite, and
lease duration is an exact bounded integer. Backend results are checked at
the worker boundary as opaque private asset identifiers before the completion
transition. Invalid references become a sanitized non-retryable job failure
instead of escaping during completion and leaving the job running until lease
expiry.

This is source-level validation only; worker execution, database behavior,
backend adapters and recovery still require deployment acceptance.
