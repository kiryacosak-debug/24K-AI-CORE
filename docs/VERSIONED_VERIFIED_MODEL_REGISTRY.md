# Versioned verified model registry

A candidate is first loaded through `VerifiedCheckpointLoader`, then checked
against the full `PipelineCompatibilitySpec` and exact engine/pipeline object
binding. Only after these checks is its immutable (model ID, version) record
stored as an inactive candidate.

Promotion then requires:
- a registered candidate version;
- an exact checkpoint SHA-256 match;
- an `ELIGIBLE` revision-gate result with task coverage;
- explicit operator/approval identifiers;
- compare-and-swap against the exact active version used for evaluation.

Inference resolves the active version through the same registry. A pointer
cannot resolve to an unregistered candidate. The in-memory implementation is
not durable and does not provide production traffic switching; production
must inject a durable transactional active-version store and coordinate
runtime worker refresh/rollback. Candidate registration does not change the
active pointer.
