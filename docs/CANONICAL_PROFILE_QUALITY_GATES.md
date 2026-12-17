# Canonical Profile Quality Gates

The versioned character profile now has matching identity-evaluation adapters.

## Image and edit

`CanonicalProfileImageEvaluator` resolves the selected profile, loads its
canonical face asset within the supplied tenant scope, extracts the reference
embedding, and compares each generated image against that embedding using the
existing calibrated cosine evaluator. It also invokes a profile-bound body
geometry evaluator. The combined report passes only when both identity and
geometry pass.

Inject it into `NativeFlowImageEngine(body_geometry_evaluator=...)`. The
existing engine quality gate rejects the image before artifact storage when
the combined report fails. Because image generation and image editing share
the same engine path, the same identity and geometry standard applies to both.

The evaluator requires a deployment-provided identity feature extractor,
tenant asset loader, and geometry-evaluator factory. Thresholds must be
calibrated for the chosen encoder and operating domain. The default face
quality score is 1.0 only when no face-quality extractor is supplied; for
production, supply a real face-quality extractor and a nonzero calibrated
minimum.

## Video

`CanonicalProfileVideoEvaluator` wraps a frame-signal evaluator and replaces
each frame's identity score with the lower of the base score and similarity
against the profile's canonical face embedding. It requires exactly one base
signal per frame and preserves frame indices.

Compose it around `BodyGeometryVideoEvaluator` (which itself wraps the
existing evaluator) and inject the composition as
`NativeVideoEngine(temporal_evaluator=...)`. The existing temporal policy
then rejects identity drift or geometry instability before MP4 encoding and
artifact storage.

## Honest limits

These adapters connect canonical profile data to the existing evaluation
gates; they do not train or improve the underlying feature extractors.
Identity quality depends on licensed, trained, domain-calibrated face models.
The profile registry is still in-memory and must be persisted and constructed
per tenant by deployment. Profile-bound video composition is an explicit
deployment wiring step, not an automatic global default. No tests, CI,
merge, or deployment are performed as part of this construction change.
