# Cognitive memory integration

`CognitiveMemory` now composes four explicit stores: episodic events, semantic
concepts/relations, belief evidence, and provenance-aware retrieval. It also
exposes repeated-error patterns for a caller to inspect.

A caller must provide a tenant ID to retrieve or attach lexical memories to a
concept context. The in-memory implementation is a testable composition layer,
not a production authentication boundary or durable store. It does not infer
causality from repeated errors, automatically change beliefs, or update model
weights. Promotion of a proposed semantic relation still requires explicit,
verified evidence.
