# Verified outcome → durable experience → candidate learning

This stage closes the supervised experience path without allowing an unverified
client claim to become a training label.

## 1. Observe the actual plan result

`PlanExecutionObserver` records the planned goal and ordered action sequence.
The canonical outcome records the observed final goal state **and** the actual
ordered action trace. A goal reached by a different action sequence is a
verified mismatch for that plan, not a successful execution of it.

`validate_observation` reconciles the supplied observation against the
observer's recorded plan and append-only outcome ledger. Reconstructed or
modified observation objects cannot change the canonical action trace.

## 2. Convert verified outcomes into labeled experiences

`ingest_verified_plan_experience` accepts only outcomes marked verified with
non-empty provenance and matching rights-cleared training examples.

- Positive target `1.0`: the goal was achieved and the exact planned action
  sequence was observed.
- Negative target `0.0`: the verified goal was not achieved or the observed
  action sequence deviated from the plan.
- Unverified outcomes: rejected before memory or corpus mutation.

The caller supplies the training text, action label, and license. The system
does not invent labels from free-form feedback. The action label is bound to
the first planned action and the example group is bound to the prediction ID.

After the native model encodes the experience, the configured persistent
associative memory applies tenant and rights checks plus its retention policy.
Only retained or reinforced experiences proceed to the training corpus.
When an experience store is supplied, the rights-cleared example is also
written to that tenant's durable corpus before the in-memory view is updated.

## 3. Durable experience corpus

`SQLiteCognitiveExperienceStore` provides a local durable adapter with:

- authenticated tenant scoping;
- append-only examples and canonical-text deduplication;
- explicit source, license, and rights fields;
- atomic batch insertion and reload into `CognitiveExperienceCorpus`.

SQLite is suitable for development and a single-host deployment. It is not
the production multi-instance database. A shared transactional PostgreSQL
experience repository and production retention/backup policy remain required
before multi-worker deployment.

## 4. Train and register a candidate

`train_from_persistent_experiences`:

1. loads only the authenticated tenant's persisted corpus;
2. checks that deterministic train, validation, and test splits are non-empty;
3. calls the existing native controlled-learning pipeline;
4. evaluates the isolated candidate against the held-out test split;
5. writes a private checkpoint and registers a version only when promotion
   succeeds.

An unpromoted candidate is not checkpointed or registered. Even a promoted
candidate is **not activated** by this workflow. Activation remains a separate,
explicit registry operation.

## 5. What this does and does not prove

Automated tests cover canonical trace validation, positive/negative labels,
unverified rejection, rights enforcement, tenant isolation, SQLite reload,
and promotion-gated checkpoint registration.

This code path is implemented and CI-tested. It has not yet been run against a
provisioned production PostgreSQL/S3 deployment or trained on a large,
representative, rights-cleared real-world corpus. CI uses CPU tests; it does
not demonstrate useful large-scale training performance or general intelligence.
