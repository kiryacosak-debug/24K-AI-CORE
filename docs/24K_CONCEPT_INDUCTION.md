# 24K context-bounded concept induction

The induction engine turns repeated, verified relation observations into
candidate relation proposals. It is a bounded symbolic induction mechanism,
not a trained neural learner or a general intelligence claim.

## Rules

- Every observation has an ID, exact context, relation triple, source, and
  explicit verification and polarity.
- Only verified observations count toward the minimum support threshold.
- Support is counted separately for each exact context and polarity.
- Opposite-polarity observations are preserved as counter-evidence and mark
  a proposal as contested.
- Proposals retain the IDs of all supporting and contradicting observations.
- The engine does not create concepts, write to semantic memory, resolve
  conflicts, or promote proposals to facts. A separate review/acceptance
  operation must be designed before proposals can enter the semantic graph.

## Limits

The engine currently operates on structured observations supplied by trusted
upstream extraction. It does not discover relations from raw images, text, or
unstructured episodes, and it does not autonomously verify sources. Those are
separate perception and evidence-validation problems.
