# Native experience encoder and durable cognitive memory

Architecture revision 6 adds learned `experience_key` and
`experience_value` projections to the native associative memory module.
`NativeCognitiveCore.encode_memory_experience` pools the model's own causal
transformer representation and optional configured visual tokens, then emits
one key/value pair per input sequence. It uses no external embedding API.

`PersistentAssociativeMemory.accept_experience` validates rights and model
width, runs the native encoder in evaluation mode, restores the prior model
mode, and passes the resulting vectors through tenant-scoped consolidation.
`retrieve_for_experience` encodes the current context with the same model
and retrieves matching durable memories. `CognitiveCycle.accept_experience`
and `memory_model_inputs_for_context` expose these operations.

No raw text, images, or prompt content is persisted by this bridge; only the
encoded vectors and source/license metadata are stored by the repository.
The model is randomly initialized unless a verified native checkpoint is
loaded, so this encoder is trainable architecture, not evidence of learned
general semantics yet. PostgreSQL still requires migration 0005 and a live
configured database for production persistence.
