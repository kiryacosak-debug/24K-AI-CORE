# Controlled Cognitive Learning and Release

`CognitiveLearningRelease` joins the already controlled learning path to the
private checkpoint registry without bypassing the evaluation gates.

## Release sequence

1. The cognitive cycle calls `learn_from_corpus`.
2. The corpus enforces rights checks and deterministic group-separated
   train/validation/test splits; tokenizer fitting uses the train split only.
3. A candidate is trained in isolation and evaluated against the same held-out
   test set as the active baseline.
4. If promotion is rejected, the release controller returns the learning
   result and writes no checkpoint or registry entry.
5. If promotion succeeds, the candidate checkpoint is serialized and written
   to the tenant's private object namespace. The serialized-byte SHA-256 and
   model-state SHA-256 remain distinct.
6. The version is registered as immutable. Activation is opt-in and separate.

## Compare-and-swap activation

When activation is requested, callers must supply the active version they
expect to replace. Use `expected_active_version=None` when no version should
yet be active, or the exact current version string for an update. A stale
expectation raises `ConcurrentActivationError` and does not append an
activation event or replace the active pointer.

The PostgreSQL implementation serializes activation attempts with a
transaction-scoped advisory lock keyed by tenant and model, then checks the
expected pointer and writes the pointer plus immutable activation event in
one transaction. The in-memory implementation provides equivalent locking
semantics for tests only.

## Atomic model loading

The active checkpoint loader checks the artifact digest, uses restricted
weights-only deserialization, validates architecture and every tensor, and
loads into a staged copy first. The live model is updated only after the staged
state matches the registered model-state digest. A failed verification leaves
the live model unchanged.

## Operational boundary

This is a tested software release path, not proof of autonomous intelligence
or a production deployment. PostgreSQL, private object storage, credentials,
and worker/runtime provisioning must still be configured before production
activation. No external model API is used as the cognitive reasoning engine.
