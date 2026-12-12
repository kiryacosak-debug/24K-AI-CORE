# Verified Feedback Ingestion

The cognitive cycle can now bridge an audited prediction/outcome pair into
the native supervised-learning corpus through
`CognitiveCycle.ingest_verified_training_feedback`.

The bridge fails closed unless the ledger reports MATCH or MISMATCH from a
verified outcome with provenance. The supplied training example must also
carry verified usage rights, use the same source as the observed outcome, and
be grouped under `feedback:<prediction_id>` so all examples tied to that
prediction remain in one deterministic dataset split.

Labels and text are deliberately not inferred from free-form feedback. The
caller must supply explicit text, action target, value target, and license.
The corpus then passes through train-only tokenization, isolated candidate
training, validation checkpoint selection, and held-out promotion gates.

This is a supervised feedback-ingestion path, not autonomous online learning.
No model weights are updated when feedback is ingested; training and promotion
remain explicit, separately invoked operations.
