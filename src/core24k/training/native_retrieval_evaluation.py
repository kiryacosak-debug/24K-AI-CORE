"""Held-out retrieval evaluation for native dense encoders and rerankers.

Metrics are descriptive acceptance evidence, not automatic checkpoint promotion.
Every query/candidate carries explicit rights provenance and dataset separation.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Sequence

from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.memory.cognitive import UnifiedMemoryHit


@dataclass(frozen=True)
class RetrievalEvaluationCandidate:
    candidate_id: str
    content: str
    relevance: int
    source: str
    license_id: str
    consent_record_id: str
    rights_verified: bool

    def __post_init__(self) -> None:
        for name, maximum in (
            ("candidate_id", 256), ("content", 50000), ("source", 2048),
            ("license_id", 512), ("consent_record_id", 512),
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip() or len(value) > maximum:
                raise ValueError(f"{name} must be non-empty and at most {maximum} characters")
        if type(self.relevance) is not int or not 0 <= self.relevance <= 3:
            raise ValueError("relevance must be an integer in [0, 3]")
        if self.rights_verified is not True:
            raise PermissionError("retrieval evaluation requires verified candidate rights")


@dataclass(frozen=True)
class RetrievalEvaluationQuery:
    query_id: str
    query: str
    candidates: tuple[RetrievalEvaluationCandidate, ...]
    rights_verified: bool

    def __post_init__(self) -> None:
        if not isinstance(self.query_id, str) or not self.query_id.strip():
            raise ValueError("query_id must be non-empty")
        if not isinstance(self.query, str) or not self.query.strip() or len(self.query) > 4000:
            raise ValueError("query must be non-empty and bounded")
        if self.rights_verified is not True:
            raise PermissionError("retrieval evaluation query requires verified rights")
        if not isinstance(self.candidates, tuple) or not 2 <= len(self.candidates) <= 128:
            raise ValueError("each query requires 2..128 candidates")
        ids = [item.candidate_id for item in self.candidates]
        if len(ids) != len(set(ids)):
            raise ValueError("candidate IDs must be unique within a query")
        if not any(item.relevance > 0 for item in self.candidates):
            raise ValueError("each evaluation query must have at least one relevant candidate")


@dataclass(frozen=True)
class RetrievalMetricSet:
    queries: int
    recall_at_1: float
    recall_at_5: float
    mean_reciprocal_rank: float
    ndcg_at_5: float


@dataclass(frozen=True)
class NativeRetrievalEvaluationReport:
    tenant_id: str
    training_dataset_id: str
    evaluation_dataset_id: str
    dense_encoder_fingerprint: str
    dense_encoder_promotion_sha256: str
    reranker_fingerprint: str | None
    reranker_promotion_sha256: str | None
    dense_metrics: RetrievalMetricSet
    reranked_metrics: RetrievalMetricSet | None
    report_sha256: str


def _digest(value: str, field: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(
        char not in "0123456789abcdef" for char in value
    ):
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    return value


def _metrics(rows: Sequence[tuple[tuple[int, ...], tuple[int, ...]]]) -> RetrievalMetricSet:
    if not rows:
        raise ValueError("evaluation dataset is empty")
    recall1 = recall5 = reciprocal = ndcg5 = 0.0
    for relevance, order in rows:
        relevant = {index for index, value in enumerate(relevance) if value > 0}
        top1 = order[:1]
        top5 = order[:5]
        recall1 += len(relevant.intersection(top1)) / len(relevant)
        recall5 += len(relevant.intersection(top5)) / len(relevant)
        first = next((rank for rank, index in enumerate(order, 1) if index in relevant), None)
        reciprocal += 0.0 if first is None else 1.0 / first
        dcg = sum((2 ** relevance[index] - 1) / math.log2(rank + 1)
                  for rank, index in enumerate(top5, 1))
        ideal = sorted(relevance, reverse=True)[:5]
        idcg = sum((2 ** value - 1) / math.log2(rank + 1)
                   for rank, value in enumerate(ideal, 1))
        ndcg5 += dcg / idcg if idcg else 0.0
    count = float(len(rows))
    return RetrievalMetricSet(len(rows), recall1 / count, recall5 / count,
                              reciprocal / count, ndcg5 / count)


def evaluate_native_retrieval(
    *,
    dense_encoder: object,
    reranker: object | None,
    queries: Sequence[RetrievalEvaluationQuery],
    context: PrincipalContext,
    context_ref: str,
    training_dataset_id: str,
    evaluation_dataset_id: str,
    minimum_queries: int = 20,
) -> NativeRetrievalEvaluationReport:
    """Evaluate held-out ranking; never changes weights or promotes checkpoints."""
    if not isinstance(context, PrincipalContext):
        raise TypeError("authenticated PrincipalContext is required")
    tenant_id = context.tenant.tenant_id
    require_same_tenant(tenant_id, context)
    if not isinstance(context_ref, str) or not context_ref.startswith(tenant_id + ":"):
        raise PermissionError("evaluation context must be bound to the authenticated tenant")
    for value, name in ((training_dataset_id, "training_dataset_id"),
                        (evaluation_dataset_id, "evaluation_dataset_id")):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be non-empty")
    if training_dataset_id == evaluation_dataset_id:
        raise ValueError("training and evaluation dataset IDs must be distinct")
    if type(minimum_queries) is not int or not 1 <= minimum_queries <= 10000:
        raise ValueError("minimum_queries must be between 1 and 10000")
    if not isinstance(queries, Sequence) or not minimum_queries <= len(queries) <= 10000:
        raise ValueError("held-out query count is outside configured bounds")
    if not callable(getattr(dense_encoder, "encode_query", None)) or not callable(
        getattr(dense_encoder, "encode_documents", None)
    ):
        raise TypeError("dense_encoder must implement encode_query and encode_documents")
    dense_fingerprint = _digest(getattr(dense_encoder, "checkpoint_fingerprint", ""),
                                "dense encoder checkpoint fingerprint")
    dense_promotion = _digest(getattr(dense_encoder, "promotion_report_sha256", ""),
                              "dense encoder promotion report")
    if reranker is not None:
        if not callable(getattr(reranker, "rerank", None)):
            raise TypeError("reranker must implement rerank")
        reranker_fingerprint = _digest(getattr(reranker, "checkpoint_fingerprint", ""),
                                       "reranker checkpoint fingerprint")
        reranker_promotion = _digest(getattr(reranker, "promotion_report_sha256", ""),
                                     "reranker promotion report")
    else:
        reranker_fingerprint = reranker_promotion = None

    dense_rows = []
    reranked_rows = []
    seen_queries: set[str] = set()
    for item in queries:
        if not isinstance(item, RetrievalEvaluationQuery):
            raise TypeError("queries must contain RetrievalEvaluationQuery records")
        if item.query_id in seen_queries:
            raise ValueError("evaluation query IDs must be unique")
        seen_queries.add(item.query_id)
        documents = tuple(candidate.content for candidate in item.candidates)
        query_vector = tuple(float(x) for x in dense_encoder.encode_query(item.query))
        document_vectors = dense_encoder.encode_documents(documents)
        if len(query_vector) == 0 or len(document_vectors) != len(documents):
            raise ValueError("dense encoder returned incompatible embedding dimensions")
        if any(not math.isfinite(value) for value in query_vector):
            raise ValueError("dense encoder returned non-finite query embedding values")
        qnorm = math.sqrt(sum(x * x for x in query_vector))
        if not math.isfinite(qnorm) or qnorm == 0:
            raise ValueError("dense encoder returned a zero or invalid query embedding")
        dense_scores = []
        for vector in document_vectors:
            values = tuple(float(x) for x in vector)
            if len(values) != len(query_vector) or any(not math.isfinite(x) for x in values):
                raise ValueError("dense encoder returned invalid embedding values")
            norm = math.sqrt(sum(x * x for x in values))
            if not math.isfinite(norm) or norm == 0 or qnorm == 0:
                raise ValueError("dense encoder returned a zero or invalid embedding")
            dense_scores.append(sum(a * b for a, b in zip(query_vector, values)) / (qnorm * norm))
        dense_order = tuple(sorted(range(len(dense_scores)),
                                   key=lambda index: (-dense_scores[index], item.candidates[index].candidate_id)))
        relevance = tuple(candidate.relevance for candidate in item.candidates)
        dense_rows.append((relevance, dense_order))

        if reranker is not None:
            hits = tuple(UnifiedMemoryHit(
                kind="held_out_retrieval", status="evaluation_only",
                content=candidate.content, score=max(0.0, min(1.0, (dense_scores[index] + 1.0) / 2.0)),
                source=candidate.source,
            ) for index, candidate in enumerate(item.candidates))
            scores = reranker.rerank(
                item.query, hits, context_ref=context_ref,
                tenant_id=tenant_id, context=context,
            )
            if not isinstance(scores, Sequence) or isinstance(scores, (str, bytes)):
                raise TypeError("reranker must return a sequence of candidate scores")
            if len(scores) != len(hits):
                raise ValueError("reranker must score every held-out candidate exactly once")
            by_index = {}
            for score in scores:
                index = getattr(score, "candidate_index", None)
                value = getattr(score, "score", None)
                if type(index) is not int or not 0 <= index < len(hits):
                    raise ValueError("reranker returned an invalid candidate index")
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0):
                    raise ValueError("reranker score must be finite and in [0, 1]")
                if index in by_index:
                    raise ValueError("reranker returned duplicate candidate scores")
                by_index[index] = float(value)
            if set(by_index) != set(range(len(hits))):
                raise ValueError("reranker must score every held-out candidate exactly once")
            rerank_order = tuple(sorted(by_index, key=lambda index: (
                -by_index[index], item.candidates[index].candidate_id,
            )))
            reranked_rows.append((relevance, rerank_order))

    dense_metrics = _metrics(dense_rows)
    reranked_metrics = _metrics(reranked_rows) if reranker is not None else None
    payload = {
        "tenant_id": tenant_id,
        "training_dataset_id": training_dataset_id,
        "evaluation_dataset_id": evaluation_dataset_id,
        "dense_encoder_fingerprint": dense_fingerprint,
        "dense_encoder_promotion_sha256": dense_promotion,
        "reranker_fingerprint": reranker_fingerprint,
        "reranker_promotion_sha256": reranker_promotion,
        "dense_metrics": dense_metrics.__dict__,
        "reranked_metrics": None if reranked_metrics is None else reranked_metrics.__dict__,
        "query_ids": sorted(seen_queries),
    }
    report_sha256 = hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()
    return NativeRetrievalEvaluationReport(
        tenant_id, training_dataset_id, evaluation_dataset_id,
        dense_fingerprint, dense_promotion, reranker_fingerprint,
        reranker_promotion, dense_metrics, reranked_metrics, report_sha256,
    )
