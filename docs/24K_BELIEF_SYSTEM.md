# 24K Belief System — Stage 2: Evidence and Uncertainty

## Purpose

The belief layer records what the system has evidence for without pretending that an observation is automatically true. It is a native component of 24K AI CORE and has no external model or API dependency.

## Implemented

- Structured propositions: subject, attribute, and value.
- Evidence records with unique IDs, source, provenance, confidence, polarity, and timezone-aware observation time.
- Append-only evidence storage; conflicting observations are retained rather than overwritten.
- Four explicit assessments: unknown, supported, refuted, and contested.
- Separate strongest-support and strongest-refutation signals. Confidence is not presented as a calibrated probability of truth.
- Duplicate-ID and malformed-evidence rejection, including atomic validation of evidence batches.
- Conservative bridge to symbolic planning: only uncontested supported propositions above a configurable evidence threshold become planner facts. Unknown, refuted, and contested claims remain excluded with explicit reasons.

## Deliberate limits

This is an evidence ledger, not yet a full probabilistic Bayesian network, causal model, or natural-language fact extractor. It does not independently verify sources, infer truth from popularity, or learn source reliability. The projection threshold is a policy gate, not a calibrated probability of truth.

## Next

1. Temporal validity and belief revision without deleting historical evidence.
2. Source reliability calibration from independently evaluated outcomes.
3. Typed observations from native perception components.
4. A deliberation cycle connecting belief assessment to symbolic planning, then evaluating action outcomes.
