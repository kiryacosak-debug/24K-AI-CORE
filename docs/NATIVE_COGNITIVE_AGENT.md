# Native Cognitive Agent Integration

`NativeCognitiveAgent` is the first runtime bridge that makes the trained
native cognitive network participate in the symbolic cognitive cycle.

For each request it:
1. Encodes user text with the native 24K byte-BPE tokenizer.
2. Acquires one verified model/version snapshot from
   `CognitiveServingRuntime`.
3. Retrieves tenant-scoped associative memories when configured and an
   authenticated principal context is supplied.
4. Runs the native transformer with text, optional visual tokens and retrieved
   memory slots.
5. Converts its learned action head into ontology-indexed action priorities.
6. Gives those priorities to the evidence-grounded symbolic planner.
7. Records the resulting plan in the shared learning ledger for later verified
   execution feedback and revision.

The neural policy only affects action tie-breaking. It cannot manufacture
belief evidence, bypass hard constraints, override action preconditions, or
escape planner depth/expansion limits. The output is a proposal, not an
executed action. A trusted execution monitor must later call the existing
`observe_plan` path with the actual observed actions and final state.
Only verified observations can support reasoning revision.

The model, tokenizer and action ontology must be version-compatible. The
agent fails closed on vocabulary, action-head or action-label mismatch.
Durable memory requires an authenticated `PrincipalContext`; there is no
cross-tenant retrieval fallback.

This is an integrated inference/control primitive, not autonomous general
intelligence. It becomes meaningfully learned only after a sufficiently broad,
rights-cleared corpus trains the native model and held-out evaluation validates
its behavior.
