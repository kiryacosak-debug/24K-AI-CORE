# Explicit acceptance of induced relations

Induction proposals are hypotheses and remain outside semantic memory by
default. `CognitiveMemory.accept_induced_relation` is a separate explicit
operation. It requires:

1. A proposal with status `supported`, not `contested`.
2. Existing subject and object concepts whose labels exactly match the
   proposal.
3. A matching proposition in the belief ledger assessed as supported and
   uncontested.
4. An explicitly selected evidence ID among the supporting evidence.

The accepted semantic edge retains its exact context reference, evidence ID,
and source. Rejected proposals do not mutate semantic memory. This is an
acceptance gate, not autonomous truth verification: the trustworthiness of
the evidence and the caller's authority remain external responsibilities.
