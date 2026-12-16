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
