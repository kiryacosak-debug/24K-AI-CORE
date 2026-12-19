"""Offline retrieval-quality metrics over independently judged query sets."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

from core24k.auth.session import PrincipalContext, require_same_tenant


@dataclass(frozen=True)
class RetrievalEvaluationCase:
    query_id: str
    query: str
    relevant_ids: frozenset[str]

    def __post_init__(self) -> None:
        if not isinstance(self.query_id, str) or not self.query_id.strip() or len(self.query_id) > 128:
            raise ValueError("query_id must be non-empty and at most 128 characters")
        if not isinstance(self.query, str) or not self.query.strip() or len(self.query) > 4000:
            raise ValueError("query must be non-empty and at most 4000 characters")
        if not isinstance(self.relevant_ids, frozenset) or not self.relevant_ids:
            raise ValueError("relevant_ids must be a non-empty frozenset")
        if any(not isinstance(item, str) or not item.strip() or len(item) > 256
               for item in self.relevant_ids):
            raise ValueError("relevant IDs must be bounded non-empty strings")


@dataclass(frozen=True)
class RetrievalQueryMetrics:
    query_id: str
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float
    retrieved_count: int
    relevant_count: int


@dataclass(frozen=True)
class RetrievalEvaluationReport:
    k: int
    query_count: int
    mean_precision_at_k: float
    mean_recall_at_k: float
    mean_reciprocal_rank: float
    mean_ndcg_at_k: float
    per_query: tuple[RetrievalQueryMetrics, ...]


def evaluate_unified_retrieval(
    retriever: Any,
    cases: Sequence[RetrievalEvaluationCase],
    *,
    tenant_id: str,
    context_ref: str,
    context: PrincipalContext,
    k: int = 5,
) -> RetrievalEvaluationReport:
    """Evaluate an authenticated retriever against a separate held-out judgment set."""
    if not callable(getattr(retriever, "retrieve_unified", None)):
        raise TypeError("retriever must implement retrieve_unified()")
    if not isinstance(context, PrincipalContext):
        raise TypeError("authenticated PrincipalContext is required")
    require_same_tenant(tenant_id, context)
    if not isinstance(context_ref, str) or not context_ref.strip():
        raise ValueError("context_ref must be non-empty")
    if type(k) is not int or not 1 <= k <= 100:
        raise ValueError("k must be an integer in [1, 100]")
    if not isinstance(cases, Sequence) or isinstance(cases, (str, bytes)) or not cases:
        raise ValueError("cases must be a non-empty sequence")
    if any(not isinstance(case, RetrievalEvaluationCase) for case in cases):
        raise TypeError("all evaluation cases must be RetrievalEvaluationCase instances")
    if len({case.query_id for case in cases}) != len(cases):
        raise ValueError("evaluation query IDs must be unique")

    per_query = []
    for case in cases:
        hits = retriever.retrieve_unified(
            case.query, context_ref=context_ref, tenant_id=tenant_id,
            limit=k, context=context,
        )
        ranked_ids: list[str] = []
        for hit in hits:
            for identifier in tuple(hit.evidence_ids) + tuple(hit.links):
                if identifier not in ranked_ids:
                    ranked_ids.append(identifier)
        ranked_ids = ranked_ids[:k]
        relevant = set(case.relevant_ids)
        binary = [1 if identifier in relevant else 0 for identifier in ranked_ids]
        relevant_found = sum(binary)
        first_rank = next((index + 1 for index, value in enumerate(binary) if value), None)
        dcg = sum(value / math.log2(index + 2) for index, value in enumerate(binary))
        ideal_count = min(len(relevant), k)
        ideal_dcg = sum(1.0 / math.log2(index + 2) for index in range(ideal_count))
        per_query.append(RetrievalQueryMetrics(
            query_id=case.query_id,
            precision_at_k=relevant_found / k,
            recall_at_k=relevant_found / len(relevant),
            reciprocal_rank=1.0 / first_rank if first_rank is not None else 0.0,
            ndcg_at_k=dcg / ideal_dcg if ideal_dcg else 0.0,
            retrieved_count=len(ranked_ids),
            relevant_count=len(relevant),
        ))
    count = len(per_query)
    return RetrievalEvaluationReport(
        k=k, query_count=count,
        mean_precision_at_k=sum(item.precision_at_k for item in per_query) / count,
        mean_recall_at_k=sum(item.recall_at_k for item in per_query) / count,
        mean_reciprocal_rank=sum(item.reciprocal_rank for item in per_query) / count,
        mean_ndcg_at_k=sum(item.ndcg_at_k for item in per_query) / count,
        per_query=tuple(per_query),
    )
