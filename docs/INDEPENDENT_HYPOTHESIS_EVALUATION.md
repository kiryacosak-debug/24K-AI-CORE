# Independent hypothesis evaluation

Induced relation proposals are hypotheses, not facts. Before semantic-memory acceptance, the native HypothesisEvaluator requires a separate held-out observation set. Test IDs must be unique and disjoint from all induction evidence. Only verified observations from the exact same context and exact relation tuple count.

The default gate requires three independent matches and 100% accuracy. Any verified opposite-polarity observation marks the evaluation contested; insufficient samples remain insufficient. The evaluation is bound to the exact relation tuple and its test observation IDs. CognitiveMemory rejects missing, mismatched, contested, rejected, or insufficient evaluations before writing a semantic relation.

This is a deterministic symbolic validation gate. It does not autonomously gather data, establish that a source is truly independent, infer causal relationships, or update neural weights. Verification and provenance quality remain external responsibilities.
