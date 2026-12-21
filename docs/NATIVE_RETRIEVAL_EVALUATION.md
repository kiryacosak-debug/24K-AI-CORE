# Native retrieval evaluation

`core24k.training.native_retrieval_evaluation` evaluates an operator-trained dense text encoder and, optionally, a tenant-scoped reranker on held-out retrieval queries.

The evaluator reports true item-level Recall@1 and Recall@5 (relevant items retrieved divided by all relevant items), mean reciprocal rank and NDCG@5 for dense ranking and (when configured) reranked ordering. It enforces:

- an authenticated tenant and tenant-prefixed context reference;
- distinct training and evaluation dataset IDs;
- bounded query and candidate counts, unique query/candidate IDs and at least one relevant candidate per query;
- explicit rights verification and source/license/consent provenance for every query and candidate;
- finite, dimension-compatible dense embeddings;
- exactly one finite reranker score for every candidate;
- checkpoint fingerprints and promotion-report digests for the evaluated encoder and reranker.

The report digest is deterministic over the dataset identifiers, evaluated checkpoint identities, metrics and query IDs. The evaluator does not train, alter, approve or promote weights. The operator must independently review dataset provenance, thresholds and report results before deployment. This module is source-only; no model checkpoint, vector database or production evaluation has been supplied or run.


Held-out reranker evaluation now validates the adapter result as a bounded sequence, requires exactly one score per candidate, and rejects non-finite or out-of-range scores before ranking. This keeps evaluation behavior aligned with the production reranker contract.
