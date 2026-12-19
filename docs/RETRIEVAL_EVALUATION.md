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
\n## Optional reranker adapter\n\n`CognitiveMemory` accepts an optional `MemoryReranker`. It receives a bounded candidate batch and the authenticated tenant/context, and must return exactly one `MemoryRerankScore` per supplied candidate index. Duplicate, missing, out-of-range and non-finite scores are rejected. The adapter blends the reranker with the existing hybrid score; it does not fabricate a model. A trained or independently validated provider and benchmark evidence are still required before enabling it in production.\n