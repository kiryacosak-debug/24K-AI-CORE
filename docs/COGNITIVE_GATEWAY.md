# Authenticated cognitive gateway

The gateway can expose the native cognitive runtime without creating a second
chat model. Pass a tenant-bound `NativeCognitiveSystem` through the
`cognitive_system` argument to `create_app`.

## Conversation turn

`POST /v1/cognition/turn` requires the same verified bearer authentication as
the other private gateway routes. The request body is bounded and rejects
unknown fields:

```json
{
  "message": "Summarize what the system knows about this project.",
  "conversation_id": "project-session-01",
  "max_new_tokens": 128,
  "memory_limit": 8
}
```

The route delegates to the central orchestrator's `cycle` task. That path
performs tenant-scoped unified memory retrieval and native conversation
generation, then returns the conversation identifier, response text, bounded
history count, and a compact evidence-status audit.

The endpoint does not accept a tenant identifier from the request body. Tenant
scope comes only from the verified `PrincipalContext`. Conversation text is
working context, not verified knowledge or automatic training data.

If the cognitive runtime is not injected, the endpoint returns HTTP 503. It
does not silently fall back to a hosted or paid model. The deployment remains
responsible for constructing the active model runtime, tokenizer, ontology,
and durable stores.

## Operational boundary

This route exposes the existing native model architecture; it does not imply
that model weights have been trained or that production-quality dialogue has
been demonstrated. Model readiness, durable database migrations, GPU capacity,
retention policy, and rate limiting remain deployment requirements.


## Unified memory search

`POST /v1/cognition/memory/search` uses the same verified tenant context and
returns ranked semantic, evidence, and episodic hits with their epistemic
status, provenance source, evidence links, and retrieval score.

```json
{
  "query": "verified image ingestion pipeline",
  "limit": 8
}
```

The route exposes only the current authenticated tenant's retrieval results.
A score is a retrieval signal, not a truth probability; callers must preserve
the returned status and provenance instead of presenting every hit as fact.
