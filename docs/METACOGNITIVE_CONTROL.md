# Metacognitive Control

The native cognitive cycle exposes a deterministic metacognitive audit over
explicit runtime signals: model confidence, evidence volume, independent
source count, unresolved conflicts, missing context, finite outputs, and
unsupported modalities.

The controller returns PROCEED, REVIEW, or DEFER with machine-readable reason
codes and declared limits. Missing required context, unsupported modalities,
or non-finite outputs fail closed to DEFER. Weak evidence, unresolved
contradictions, or low confidence require REVIEW.

This is bounded operational metacognition, not proof of introspective access
to hidden model reasoning. It does not silently alter beliefs, policies,
weights, or execute actions. Thresholds are configurable at controller
construction; callers remain responsible for supplying trustworthy signals.
