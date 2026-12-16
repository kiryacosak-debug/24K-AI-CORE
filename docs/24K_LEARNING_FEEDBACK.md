# 24K Learning Feedback Ledger

## Purpose

The first native learning layer records what the system predicted, what was later
observed, and whether that observation has an explicit verification provenance.
It creates a durable conceptual boundary between prediction and evidence.

## Flow

1. Record a prediction before an action or evaluation, including strategy ID,
   expected outcome, timestamp, and optional context reference.
2. Append one canonical observed outcome for that prediction.
3. Mark an outcome verified only when a verifier/source and provenance reference
   are available.
4. Assess it as pending, unverified, match, or mismatch.
5. Aggregate verified matches and mismatches by strategy to expose an auditable
   feedback signal for a future policy-learning component.

## Safety and limitations

- Predictions and outcomes are append-only in this in-memory implementation.
- Unverified observations remain visible but never affect strategy metrics.
- Verified outcomes require a provenance reference; the ledger does not itself
  prove that the verifier is trustworthy.
- One canonical outcome is allowed per prediction in this initial version.
- Strategy accuracy is a descriptive ratio over verified exact string matches,
  not a calibrated probability or causal measure.
- No model weights, planner rules, or strategies are automatically changed.
- This is a feedback/evaluation foundation, not yet autonomous learning or
  online neural training. Durable database storage and independent verifier
  integration remain future work.
