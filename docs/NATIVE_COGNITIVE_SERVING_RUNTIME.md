# Native Cognitive Serving Runtime

`CognitiveServingRuntime` provides verified, atomic model snapshots for the
native cognitive core. It does not use a remote reasoning model.

A reload creates a fresh model through an injected architecture factory,
loads only the tenant's active registered checkpoint, verifies serialized
artifact digest, architecture configuration, tensor schema and registered
state digest, then checks that the active version did not change during the
load. Only after all checks pass is the snapshot swapped under a lock.

Readers retain the snapshot they acquired. A reload never mutates a model
already held by another inference request. If loading fails, the previously
published snapshot remains active. The runtime exposes the model and version
together so callers cannot accidentally report one version while using
another model.

This is a serving primitive, not a deployed service or proof of general
intelligence. It requires the caller to provide a correctly configured model
factory, authenticated tenant context, PostgreSQL registry and private object
store in production.
