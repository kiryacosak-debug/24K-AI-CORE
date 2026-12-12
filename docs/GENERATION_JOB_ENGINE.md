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

For production, add a transactional outbox for external dispatch, object-store result verification, queue-age/lease monitoring, rate limits and per-tenant concurrency limits. A worker must verify that uploaded reference assets belong to the same tenant before using them.


## Worker adapter boundary

`GenerationWorker` invokes a backend registered for the job operation. The backend receives a lease-aware execution context with heartbeat and cancellation polling. Transient failures are retried with capped exponential backoff; permanent failures stop immediately. Provider exception text is never persisted—only a validated short error code is stored. The backend must upload output to private asset storage and return its opaque asset identifier. This adapter does not provide inference weights, GPU scheduling, or an active worker process.
