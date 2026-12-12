# Context-Conditioned Learning Guidance

Predictions may carry an optional stable `context_ref`. The ledger computes
verified strategy performance only within an exact context match. An explicit context query uses only that exact context and never falls back to
global or other-context history. A query without a context aggregates all contexts.

`LearningGuidedPlanner.plan(..., context_ref=...)` uses isolated statistics
to order equal-depth planner branches. The minimum verified sample threshold
remains in force. Unverified observations remain visible but never contribute.

This is contextual retrieval of experience, not semantic generalization or
autonomous learning. Context identifiers are supplied by the caller; this
module does not infer similarity. The planner remains bounded BFS and only
uses priorities as tie-breakers. No policy or model weights are mutated.
