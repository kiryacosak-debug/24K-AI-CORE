# 24K AI CORE — Retrieval Evaluation

Use `core24k.memory.evaluate_unified_retrieval` with an independently judged,
held-out set of `RetrievalEvaluationCase(query_id, query, relevant_ids)`.

The evaluator requires an authenticated `PrincipalContext`, exact tenant ID,
and exact model context reference. It reports Precision@K, Recall@K, MRR and
binary nDCG@K per query and as means. Relevance judgments should use stable
source-memory/evidence IDs and must be prepared separately from the index being
evaluated to avoid train/evaluation leakage.

The evaluator does not create embeddings, labels or judgments. Compare lexical
retrieval, a trained dense provider, and any reranker against the same held-out
cases. Record dataset provenance, split hash, model/checkpoint fingerprints,
retrieval configuration and report output before promotion. Do not mark retrieval
quality as validated until independent judgments have been run and reviewed.
