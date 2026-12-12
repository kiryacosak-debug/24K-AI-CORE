# Verified outcome learning in the cognitive cycle

The native CognitiveCycle now shares one append-only LearningLedger with its plan observer and action-level evaluator. Explicit per-action predictions and outcomes are recorded through record_action_feedback. A future plan can use verified action accuracy only when the exact context_ref matches and the minimum sample count is met.

Unverified outcomes, outcomes from other contexts, and samples below the threshold contribute a zero priority. There is no global fallback when a context is requested. Caller-supplied action priorities override learned tie-break scores explicitly.

This changes deterministic symbolic planner tie-breaking only. It does not infer a root cause, change belief confidence, execute actions, mutate model weights, or autonomously accept a reasoning revision. Outcome verification and provenance remain the caller's responsibility.
