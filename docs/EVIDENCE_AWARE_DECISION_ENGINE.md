# Evidence-aware decision engine

The native decision layer evaluates caller-supplied candidate actions against an
explicit `BeliefLedger`. It is deterministic and uses no external model, API,
embedding service, or pretrained checkpoint.

## Decision procedure

1. Each candidate must declare at least one evidence proposition.
2. Evidence propositions count as covered only when the ledger marks them
   `supported`. Unknown, refuted, and contested propositions do not count.
3. Every hard constraint must be supported. Unknown, refuted, or contested
   constraints veto that candidate.
4. Eligible candidates receive a transparent score:

   `expected_utility - risk_penalty - uncertainty_penalty * (1 - coverage) + 0.1 * mean_support_strength`

   Utility and risk are explicit caller inputs; they are not learned values.
   Evidence confidence is a source assessment, not a probability of truth.
5. The engine abstains if no candidate is eligible, the best score is below
   threshold, or the top two scores are too close.
6. The result retains per-claim statuses and supporting/refuting evidence IDs.

## Boundaries

This is a symbolic choice mechanism, not autonomous reasoning or a learned
policy. It does not generate candidate actions, infer missing propositions,
verify source truth, or learn utility weights. The caller must provide a
correctly scoped belief ledger; the current belief ledger itself is not
tenant-scoped, so this module must not be used as a multi-tenant authorization
boundary. The result is an auditable decision proposal, not permission to
execute an action.
