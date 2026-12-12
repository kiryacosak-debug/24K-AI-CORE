# Verified Learning-to-Planning Bridge

## What changes

The symbolic planner accepts optional action priorities. They affect action
ordering only within the existing breadth-first search, so shorter plans retain
priority over longer plans. Without priorities, ordering remains deterministic
by action ID.

`LearningGuidedPlanner` derives a priority from each action's verified
exact-match outcome rate in `LearningLedger`. The action ID is the strategy ID.
A configurable minimum number of verified outcomes (default: three) is required;
unverified or sparse history yields neutral priority.

## Guarantees and limits

- No history is rewritten and no planner/operator/model parameters are mutated.
- Only verified outcomes already admitted by the ledger count.
- This is a deterministic tie-breaker, not causal learning or proof that an
  action will succeed in a new context.
- Exact string outcome matching is deliberately narrow; richer evaluators and
  context-conditioned policies are future work.
- The planner still uses breadth-first search and unit-depth optimality, not
  weighted-cost optimality. Action priorities do not override plan depth.
