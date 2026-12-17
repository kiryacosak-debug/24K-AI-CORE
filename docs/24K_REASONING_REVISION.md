# 24K reasoning error diagnosis and revision proposals

This module adds an auditable control loop after the prediction/outcome ledger.

## Flow

1. A prediction is recorded with its strategy and optional exact context.
2. An outcome is recorded separately. Only an outcome explicitly marked verified,
   with provenance, can trigger a revision proposal.
3. A verified mismatch can be classified as perception, reasoning, execution,
   missing context, or ambiguous evidence. The classification and diagnosis are
   explicit inputs; the system does not pretend to infer a root cause from a
   mismatch alone.
4. The proposal preserves the prior conclusion, observed outcome, strategy,
   context, diagnosis, candidate revised conclusion, and evidence references.
5. Contradictory evidence marks the proposal contested. A contested proposal
   cannot be accepted.
6. A separate explicit decision accepts or rejects a proposal. Decisions are
   append-only and timestamped.

## Safety and scope

- A correct outcome, pending outcome, or unverified outcome cannot create a proposal.
- The verified outcome ID must be among the supporting evidence references.
- The prediction's exact context is carried into the proposal; no cross-context
  generalization is performed.
- Acceptance records a decision only. It does not rewrite semantic memory,
  change planner priorities, update policy parameters, or mutate model weights.
- An accepted proposal is a reviewed candidate for a later, separately tested
  integration step—not proof that the underlying cause was correctly diagnosed.

## Current limitation

This is a deterministic audit and governance primitive. It does not yet detect
root causes autonomously, run counterfactual reasoning, or train the native
neural model. Those require calibrated diagnostic tests, evidence-producing
perception modules, and a real training/evaluation pipeline.


## Forecast calibration → reasoning revision

`ReasoningRevisionLedger.propose_from_calibration(...)` connects the action forecast calibrator to the revision ledger. It requires a verified, provenance-bearing numeric mismatch for the target prediction and a matching forecast record for the requested action. Repeated calibration history must meet the configured minimum sample count; a well-calibrated action produces no proposal.

The dominant measured error reason maps to a bounded reasoning category (perception, reasoning, execution, missing context, or ambiguous evidence). The proposal records sample count, calibration class, mean bias, mean absolute error, dominant reason, and the calibrator's conservative candidate adjustment. The verified outcome ID remains the supporting evidence reference.

This bridge does not change planner behavior. It creates a reviewable proposal only; the existing explicit decision path remains mandatory. The revision ledger is currently process-local/in-memory, so durable cross-process proposal storage is a separate persistence step and is not implied by this integration.


## Durable PostgreSQL revision journal

Apply migration `0026_reasoning_revision_ledger.sql` after the cognitive feedback migrations. Create `PostgresReasoningRevisionStore(connection_factory)` and pass it with the authenticated tenant context to `ReasoningRevisionLedger(store=..., context=...)`. The ledger restores that tenant's proposals and final decisions on construction. New proposals and decisions are persisted before they become visible in the in-process ledger.

The proposal table references the tenant's canonical prediction. The decision table references its proposal and enforces one final decision per proposal with a unique constraint. Both tables use forced row-level security keyed by `app.tenant_id`, and database triggers reject UPDATE/DELETE attempts. The store is append-only through its public API; accepted/rejected decisions do not rewrite proposal records, and acceptance still does not activate a planner or model change.


## Deterministic proposal evaluation and promotion gate

`RevisionProposalEvaluator` audits each proposal against the current canonical
prediction/outcome and an explicit set of provenance-bearing evidence records.
It detects stale prediction context, unresolved evidence references, unchanged
conclusions, and declared contradictions. It counts distinct supporting source
identifiers rather than treating repeated records from one source as independent.

The evaluator returns a structured risk, disposition, reason codes, and the
resolved evidence references. One or two distinct sources require further
review; three or more allow a low-risk result. Any stale record, unresolved
reference, or declared contradiction blocks acceptance. This is an evidence
coverage and provenance audit—not semantic proof that evidence entails a
free-text conclusion.

`ReasoningRevisionLedger.decide(..., accept=True)` now requires a matching
`RevisionEvaluation` with a READY disposition. The resulting immutable
decision stores the evaluation ID and risk in its JSON audit record. Rejection
remains available without an evaluation. No evaluation or decision changes
planner behavior, policy, memory, or model weights.


## Counterfactual replay engine

`CounterfactualEngine` replays a baseline action sequence and one or more
alternative sequences from the same explicit `WorldState`, using the declared
`ActionOperator` preconditions and effects. It reports applicability, missing
preconditions, achieved/missed goals, state differences, action costs, and
utility deltas under caller-supplied fact values.

All paths are hypothetical and deterministic. A path with an unmet precondition
is reported as inapplicable; it is never silently repaired. Utility is only the
sum of explicitly supplied fact values minus declared action costs. Missing
fact values contribute zero and are not learned estimates.

The engine does not claim that a symbolic replay predicts the physical world,
does not execute actions, and does not infer probabilities. Its comparison is
valid only within the declared state/action model. Real-world outcome evidence
and calibrated uncertainty remain separate inputs to later decision governance.


## Verified episodic experience → counterfactual evidence

`ExperienceGroundedCounterfactualEngine` joins deterministic replay to the
append-only `LearningLedger`. It indexes only outcomes explicitly marked
verified and carrying non-empty provenance. A historical record is comparable
only when its recorded plan action sequence exactly matches the candidate path;
an optional `context_ref` further restricts the search to one exact context.

For each path, the result reports verified record count, observed successful
executions, observed failures/deviations, distinct source identifiers, outcome
IDs, and context references. A success means the recorded execution followed
the exact planned action sequence and its declared goal was achieved. A failure
means the verified record did not satisfy both conditions.

This is evidence retrieval, not causal inference. It does not convert observed
frequencies into probabilities, modify symbolic utility, rewrite memory, update
the planner, or train model weights. Records with missing provenance, malformed
payloads, unverified status, or non-exact action sequences are excluded. The
caller may require an exact context to avoid mixing unlike situations.


## Verified experience consolidation

`CognitiveMemory.consolidate_verified_experiences(...)` groups only episodes
explicitly verified in the requested exact context. It clusters by subject,
event type, and actor set, then preserves distinct observed outcomes inside each
cluster. Each outcome carries its episode IDs, first/last observation times,
source diversity, and a deterministic status.

A pattern is `RECURRING` only when it meets both the configured episode-count
and distinct-source thresholds. Repetition from one source is labeled
`REPEATED_SINGLE_SOURCE`; low-support patterns remain `EMERGING`. Different
verified outcomes for the same subject/event/actor family mark the family
`CONTESTED` rather than selecting a majority outcome.

The consolidation result is a reviewable index over existing episodes. It
does not delete or rewrite episodes, merge contradictory outcomes, create
semantic facts, infer causality, or alter planner/model behavior.


## PostgreSQL experience consolidation

Verified episodic patterns can be stored as immutable, revisioned snapshots using
`PostgresExperienceConsolidationStore`. The adapter scopes every operation to an
authenticated tenant and exact context reference, installs the tenant RLS setting,
and records a SHA-256 digest for each canonical JSON snapshot. Revisions are
append-only, serialized per tenant/context with a PostgreSQL transaction advisory
lock, and can be retrieved individually as the latest snapshot or as bounded
history. Apply migration `0028_cognitive_experience_consolidation.sql` before
configuring `experience_connection_factory` on
`NativeCognitiveSystem.with_postgres_memory()`. This store persists only the
reviewable consolidation output; it does not promote patterns to facts or change
model weights, planning policy, or autonomous behavior.
