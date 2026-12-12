# Controlled Cognitive Candidate Promotion

24K never trains the currently active cognitive model in place.

`promote_cognitive_candidate` deep-copies the active native model, delegates
training of that isolated copy to a caller-supplied routine, then evaluates both
versions on the same independently supplied held-out test split. The test data
is not exposed to the training callback.

Promotion requires:
- no action-accuracy regression beyond the configured tolerance;
- no value-MAE regression beyond the configured tolerance;
- at least one measurable improvement (action accuracy or value MAE);
- finite candidate parameters; and
- an unchanged active-model state hash throughout the operation.

A rejected candidate leaves the active model object and parameters untouched.
A promoted candidate is returned as the new active model; persistence and
atomic deployment are deliberately separate operations and must be performed
by the model registry/deployment layer after this decision.

The caller is responsible for constructing rights-verified training data,
group-safe train/validation/test splits, and a deterministic test-batch factory.
The test split must not be used for training or validation. This module is
promotion control, not evidence that the model has learned general intelligence.
