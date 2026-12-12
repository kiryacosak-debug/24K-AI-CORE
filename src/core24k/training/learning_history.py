"""Append-only tenant-scoped audit history for native learning cycles."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Protocol
from uuid import uuid4

from core24k.auth.session import PrincipalContext

_HEX = re.compile(r"^[0-9a-f]{64}$")
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


@dataclass(frozen=True)
class LearningCycleRecord:
    cycle_id: str
    tenant_id: str
    model_id: str
    candidate_version: str
    dataset_sha256: str
    example_ids: tuple[str, ...]
    examples: int
    status: str
    baseline_sha256: str
    candidate_sha256: str
    baseline_metrics: Mapping[str, Any]
    candidate_metrics: Mapping[str, Any]
    rejection_reasons: tuple[str, ...]
    registered_artifact_ref: str | None
    created_by: str
    created_at: str
    benchmark_sha256: str = "0000000000000000000000000000000000000000000000000000000000000000"


class LearningCycleLedger(Protocol):
    def append(self, record: LearningCycleRecord, *, context: PrincipalContext) -> None: ...
    def list(self, *, context: PrincipalContext, model_id: str | None = None) -> tuple[LearningCycleRecord, ...]: ...


def examples_fingerprint(examples) -> str:
    """Hash a fixed evaluation subset without persisting user-provided text."""
    digest = hashlib.sha256()
    for example in sorted(examples, key=lambda item: item.example_id):
        fields = (
            example.example_id, example.group_id, example.action_id,
            format(float(example.value_target), ".17g"), example.source,
            example.license_id, hashlib.sha256(example.text.encode("utf-8")).hexdigest(),
        )
        for field in fields:
            encoded = str(field).encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
    return digest.hexdigest()


def corpus_fingerprint(corpus) -> str:
    """Hash the complete experience corpus."""
    return examples_fingerprint(corpus.examples())


def _metrics(value: Any) -> dict[str, Any]:
    return {
        "examples": int(value.examples),
        "action_accuracy": float(value.action_accuracy),
        "value_mae": float(value.value_mae),
        "value_rmse": float(value.value_rmse),
        "per_action_accuracy": [
            {"action": str(action), "accuracy": float(score), "count": int(count)}
            for action, score, count in value.per_action_accuracy
        ],
    }


def make_learning_cycle_record(
    *, context: PrincipalContext, model_id: str, candidate_version: str,
    corpus, learning, registered_artifact_ref: str | None,
    benchmark_sha256: str | None = None,
) -> LearningCycleRecord:
    if not isinstance(context, PrincipalContext):
        raise TypeError("authenticated PrincipalContext is required")
    if not isinstance(model_id, str) or not _ID.fullmatch(model_id):
        raise ValueError("model_id must be a bounded identifier")
    if not isinstance(candidate_version, str) or not _ID.fullmatch(candidate_version):
        raise ValueError("candidate_version must be a bounded identifier")
    if benchmark_sha256 is None:
        benchmark_sha256 = corpus_fingerprint(corpus)
    if not isinstance(benchmark_sha256, str) or not _HEX.fullmatch(benchmark_sha256):
        raise ValueError("benchmark_sha256 must be a SHA-256 digest")
    examples = len(corpus.examples())
    if examples <= 0:
        raise ValueError("learning cycle history requires a non-empty corpus")
    promotion = learning.promotion
    if not _HEX.fullmatch(promotion.baseline_sha256) or not _HEX.fullmatch(promotion.candidate_sha256):
        raise ValueError("learning cycle state hashes must be SHA-256 digests")
    if promotion.promoted != (registered_artifact_ref is not None):
        raise ValueError("only a promoted and registered candidate may carry an artifact reference")
    return LearningCycleRecord(
        cycle_id=str(uuid4()), tenant_id=context.tenant.tenant_id,
        model_id=model_id, candidate_version=candidate_version,
        dataset_sha256=corpus_fingerprint(corpus),
        example_ids=tuple(item.example_id for item in corpus.examples()),
        examples=examples,
        status="candidate_registered" if promotion.promoted else "candidate_rejected",
        baseline_sha256=promotion.baseline_sha256,
        candidate_sha256=promotion.candidate_sha256,
        baseline_metrics=_metrics(promotion.baseline),
        candidate_metrics=_metrics(promotion.candidate),
        rejection_reasons=tuple(promotion.reasons),
        registered_artifact_ref=registered_artifact_ref,
        created_by=context.principal.user_id,
        created_at=datetime.now(timezone.utc).isoformat(),
        benchmark_sha256=benchmark_sha256,
    )


class InMemoryLearningCycleLedger:
    """Thread-safe test adapter; production deployments use PostgreSQL."""
    def __init__(self) -> None:
        from threading import RLock
        self._lock = RLock()
        self._records: dict[tuple[str, str], LearningCycleRecord] = {}

    def append(self, record: LearningCycleRecord, *, context: PrincipalContext) -> None:
        if not isinstance(record, LearningCycleRecord):
            raise TypeError("record must be a LearningCycleRecord")
        if record.tenant_id != context.tenant.tenant_id:
            raise PermissionError("learning cycle tenant mismatch")
        key = (record.tenant_id, record.cycle_id)
        with self._lock:
            if key in self._records:
                raise ValueError("learning cycle ID already exists")
            self._records[key] = record

    def list(self, *, context: PrincipalContext, model_id: str | None = None) -> tuple[LearningCycleRecord, ...]:
        if not isinstance(context, PrincipalContext):
            raise TypeError("authenticated PrincipalContext is required")
        with self._lock:
            return tuple(sorted(
                (record for (tenant, _), record in self._records.items()
                 if tenant == context.tenant.tenant_id
                 and (model_id is None or record.model_id == model_id)),
                key=lambda record: (record.created_at, record.cycle_id),
            ))


class PostgresLearningCycleLedger:
    """Append-only PostgreSQL ledger protected by tenant RLS."""
    def __init__(self, connection_factory) -> None:
        if not callable(connection_factory):
            raise TypeError("connection_factory must be callable")
        self._connection_factory = connection_factory

    def append(self, record: LearningCycleRecord, *, context: PrincipalContext) -> None:
        if not isinstance(record, LearningCycleRecord):
            raise TypeError("record must be a LearningCycleRecord")
        if record.tenant_id != context.tenant.tenant_id:
            raise PermissionError("learning cycle tenant mismatch")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    cursor.execute(
                        "SELECT set_config('app.tenant_id', %s, true)",
                        (context.tenant.tenant_id,),
                    )
                    cursor.execute(
                        """INSERT INTO core_cognitive_learning_cycles
                        (cycle_id, tenant_id, model_id, candidate_version, dataset_sha256,
                         examples, status, baseline_sha256, candidate_sha256,
                         baseline_metrics, candidate_metrics, rejection_reasons,
                         registered_artifact_ref, created_by, created_at, example_ids,
                         benchmark_sha256)
                        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb,%s,%s,%s,%s,%s,%s)""",
                        (record.cycle_id, record.tenant_id, record.model_id,
                         record.candidate_version, record.dataset_sha256, record.examples,
                         record.status, record.baseline_sha256, record.candidate_sha256,
                         json.dumps(dict(record.baseline_metrics)),
                         json.dumps(dict(record.candidate_metrics)),
                         list(record.rejection_reasons), record.registered_artifact_ref,
                         record.created_by, record.created_at, list(record.example_ids),
                         record.benchmark_sha256),
                    )

    def list(self, *, context: PrincipalContext, model_id: str | None = None) -> tuple[LearningCycleRecord, ...]:
        if not isinstance(context, PrincipalContext):
            raise TypeError("authenticated PrincipalContext is required")
        if model_id is not None and (not isinstance(model_id, str) or not _ID.fullmatch(model_id)):
            raise ValueError("model_id must be a bounded identifier")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    cursor.execute(
                        "SELECT set_config('app.tenant_id', %s, true)",
                        (context.tenant.tenant_id,),
                    )
                    query = """SELECT cycle_id, tenant_id, model_id, candidate_version,
                        dataset_sha256, examples, status, baseline_sha256, candidate_sha256,
                        baseline_metrics, candidate_metrics, rejection_reasons,
                        registered_artifact_ref, created_by, created_at, example_ids,
                        benchmark_sha256
                        FROM core_cognitive_learning_cycles WHERE tenant_id=%s"""
                    params: tuple[Any, ...] = (context.tenant.tenant_id,)
                    if model_id is not None:
                        query += " AND model_id=%s"
                        params = (*params, model_id)
                    query += " ORDER BY created_at, cycle_id"
                    cursor.execute(query, params)
                    rows = cursor.fetchall()
        def decode(value):
            return value if isinstance(value, dict) else json.loads(value)
        return tuple(LearningCycleRecord(
            cycle_id=str(row[0]), tenant_id=str(row[1]), model_id=str(row[2]),
            candidate_version=str(row[3]), dataset_sha256=str(row[4]),
            examples=int(row[5]), status=str(row[6]),
            baseline_sha256=str(row[7]), candidate_sha256=str(row[8]),
            baseline_metrics=decode(row[9]), candidate_metrics=decode(row[10]),
            rejection_reasons=tuple(row[11]), registered_artifact_ref=row[12],
            created_by=str(row[13]),
            created_at=row[14].isoformat() if hasattr(row[14], "isoformat") else str(row[14]),
            example_ids=tuple(row[15] or ()), benchmark_sha256=str(row[16]).strip(),
        ) for row in rows)
