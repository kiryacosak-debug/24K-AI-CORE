# Native retrieval training runner

`core24k.training.native_retrieval_runner.train_native_retrieval` composes rights-validated dense contrastive batches and optional reranker batches into bounded epochs. It rejects duplicate training IDs, train/evaluation record overlap, invalid optimizer/model combinations, unbounded epoch counts and non-finite losses. It restores the best in-memory state by combined training loss and returns deterministic state digests and per-epoch losses.

The runner deliberately does not write a checkpoint, sign a promotion report, or set runtime readiness. The operator must persist the resulting state through the approved checkpoint pipeline, perform independent held-out ranking evaluation with `evaluate_native_retrieval`, review the report, and promote the artifact before injecting it into tenant retrieval services. Training data must be prepared with the provenance-aware batch builders. No datasets, trained weights or production services are included here.
