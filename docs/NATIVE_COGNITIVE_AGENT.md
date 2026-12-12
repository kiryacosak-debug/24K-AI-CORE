# Native Cognitive Agent Integration

`NativeCognitiveAgent` connects the active native 24K cognitive model to the
symbolic cognitive cycle.

For each request it tokenizes text with the native byte-BPE tokenizer, acquires
a verified model snapshot from `core24k.cognition.serving.CognitiveServingRuntime`,
retrieves tenant-scoped associative memory when configured, runs the native
transformer, and maps its action head to the versioned `ActionOntology`.
Those learned scores become action priorities for the evidence-grounded
symbolic planner. The resulting goal-reaching plan is recorded in the shared
learning ledger for later execution feedback.

Neural scores only guide symbolic tie-breaking. They cannot create belief
evidence, bypass constraints, override action preconditions or escape planner
search bounds. The agent proposes and records plans; it never executes tools.
A trusted execution monitor must later call `observe_plan` with actual actions
and the observed final state. Only verified observations can support a
reasoning revision.

Model vocabulary, action-head width and ontology labels are checked strictly.
If durable memory is enabled, an authenticated `PrincipalContext` is required;
there is no cross-tenant retrieval fallback.

This is an integrated inference/control primitive, not autonomous general
intelligence. Its behavior becomes genuinely learned only after a sufficiently
broad, rights-cleared corpus trains the native model and held-out evaluation
validates it.
