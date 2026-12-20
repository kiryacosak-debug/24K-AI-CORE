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

## Optional reranker adapter

`CognitiveMemory` accepts an optional `MemoryReranker`. It receives a bounded candidate batch and the authenticated tenant/context, and must return exactly one `MemoryRerankScore` per supplied candidate index. Duplicate, missing, out-of-range and non-finite scores are rejected. The adapter blends the reranker with the existing hybrid score; it does not fabricate a model. A trained or independently validated provider and benchmark evidence are still required before enabling it in production.

## PostgreSQL dense index adapter

`PostgresDenseMemoryRetriever` implements the dense retrieval contract and an optional `index_records` writer. It binds every query and write to the authenticated tenant, exact model context and encoder SHA-256 fingerprint; source records require verified rights and provenance. Source chunks are indexed after the provenance batch is committed, and the provenance adapter supports idempotent replay if dense indexing must be retried. The vector table is append-only and uses pgvector/HNSW. Apply migration `0039_dense_memory_vectors.sql`; the PostgreSQL deployment must provide the `vector` extension and a trained/validated `TextEmbeddingEncoder`.


## Native training and inference adapters

`core24k.memory.native_retrieval_models` adds two native paths:

- `NativeDenseTextEncoder` adapts a trained `NativeTextEncoder` plus the exact
  versioned tokenizer to the PostgreSQL `TextEmbeddingEncoder` protocol.
  Query/document vectors are mean-pooled from the native text backbone's hidden width, L2-normalized and fingerprinted by
  the operator-supplied checkpoint identity. Configure pgvector dimension to exactly match that hidden width.
- `NativeMemoryReranker` scores query/candidate pairs using the same native
  text backbone and a learned relevance head. Its inference adapter validates
  authenticated tenant/context scope and returns one bounded score per
  candidate, as required by `MemoryReranker`.
- Training batches require rights-verified source records, source/license and
  consent IDs. Dense training uses symmetric in-batch contrastive loss;
  reranker training uses supervised relevance labels and guarded optimizer
  steps with finite-gradient checks and clipping.

These are trainable architectures and adapters, not trained weights. Adapter
construction requires checkpoint and promotion-report SHA-256 identities, but
the caller must still load genuinely approved weights and provide a real
independent evaluation report. Apply migration 0039 and configure the trained
encoder through `TrustedTenantCognitiveBuilder`; configure the reranker factory
separately. Do not mark retrieval as production-ready until held-out
Precision@K, Recall@K, MRR and nDCG@K plus adversarial tenant/prompt-injection
evaluation have been reviewed.
