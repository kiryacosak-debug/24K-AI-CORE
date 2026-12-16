# Cognitive Cycle Learning Integration

The integrated `CognitiveCycle.learn_from_corpus` entry point invokes the
rights-aware controlled-learning pipeline. The caller supplies the active
native model, verified experience corpus, action ontology, and execution
device. Train-only tokenization, group-level train/validation/test isolation,
candidate-only optimization, and held-out promotion remain enforced by the
underlying pipeline.

Training now restores the checkpoint with the best validation loss before
held-out evaluation. This prevents a later, worse epoch from being evaluated
and promoted merely because it was the final epoch.

The method returns a promotion result; callers must explicitly adopt the
returned candidate and persist it through the verified model registry if it
passes. No silent replacement of the live model or automatic online training
is performed.
