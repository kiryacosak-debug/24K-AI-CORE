# Context-Conditioned Learning Guidance

Predictions may carry an optional stable `context_ref`. The ledger computes
verified strategy performance only within an exact context match. A query for
one context never falls back to global or other-context history. A contextless
query sees only contextless predictions.

`LearningGuidedPlanner.plan(..., context_ref=...)` uses isolated statistics
to order equal-depth planner branches. The minimum verified sample threshold
remains in force. Unverified observations remain visible but never contribute.

This is contextual retrieval of experience, not semantic generalization or
autonomous learning. Context identifiers are supplied by the caller; this
module does not infer similarity. The planner remains bounded BFS and only
uses priorities as tie-breakers. No policy or model weights are mutated.
