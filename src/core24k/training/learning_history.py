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
    training_history = getattr(learning, "training_history", ())
    if not isinstance(training_history, (tuple, list)):
        training_history = ()
    next_state_losses = [
        float(row["train_next_state_prediction_loss"])
        for row in training_history
        if isinstance(row, Mapping)
        and isinstance(row.get("train_next_state_prediction_loss"), (int, float))
    ]
    if any(not __import__("math").isfinite(value) or value < 0 for value in next_state_losses):
        raise ValueError("training history contains an invalid next-state loss")
    mean_next_state_loss = (
        sum(next_state_losses) / len(next_state_losses) if next_state_losses else None
    )
    difficulty_map = getattr(learning, "per_example_difficulty", None)
    if isinstance(difficulty_map, Mapping):
        bounded_difficulty_ids = {
            key for key, _ in sorted(
                ((str(key), float(value)) for key, value in difficulty_map.items()
                 if isinstance(key, str) and isinstance(value, (int, float))
                 and not isinstance(value, bool) and __import__("math").isfinite(float(value))
                 and float(value) > 0),
                key=lambda item: (-item[1], item[0]),
            )[:512]
        }
    else:
        bounded_difficulty_ids = set()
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
        candidate_metrics=_metrics(promotion.candidate) | (
            {"training_next_state_loss": mean_next_state_loss}
            if mean_next_state_loss is not None else {}
        ) | (
            {"per_example_difficulty": dict(sorted((
                (str(example_id), float(score))
                for example_id, score in learning.per_example_difficulty.items()
                if isinstance(example_id, str) and isinstance(score, (int, float))
                and __import__("math").isfinite(float(score)) and float(score) > 0
            ), key=lambda item: (-item[1], item[0]))[:512])}
            if isinstance(getattr(learning, "per_example_difficulty", None), Mapping) else {}
        ) | (
            {"per_example_error_components": {
                str(example_id): {
                    str(name): float(value) for name, value in components.items()
                    if isinstance(name, str) and isinstance(value, (int, float))
                    and not isinstance(value, bool) and __import__("math").isfinite(float(value))
                    and float(value) >= 0
                }
                for example_id, components in sorted(learning.per_example_error_components.items())
                if isinstance(example_id, str) and example_id in bounded_difficulty_ids
                and isinstance(components, Mapping)
            }} if isinstance(getattr(learning, "per_example_error_components", None), Mapping) else {}
        ),
        rejection_reasons=tuple(promotion.reasons),
        registered_artifact_ref=registered_artifact_ref,
        created_by=context.principal.user_id,
        created_at=datetime.now(timezone.utc).isoformat(),
        benchmark_sha256=benchmark_sha256,
    )



@dataclass(frozen=True)
class BenchmarkLearningTrend:
    """Comparable candidate outcomes measured against one fixed benchmark."""
    benchmark_sha256: str
    cycles: int
    improved_cycles: int
    regressed_cycles: int
    latest_cycle_id: str
    latest_candidate_version: str
    latest_status: str
    best_candidate_version: str
    best_action_accuracy: float
    best_value_mae: float


@dataclass(frozen=True)
class LearningHistoryAnalysis:
    """Read-only summary derived from the append-only cycle ledger."""
    total_cycles: int
    registered_cycles: int
    rejected_cycles: int
    improved_cycles: int
    regressed_cycles: int
    benchmark_trends: tuple[BenchmarkLearningTrend, ...]
    latest_cycle_id: str | None
    latest_status: str | None


def analyze_learning_history(
    records: tuple[LearningCycleRecord, ...] | list[LearningCycleRecord],
    *, benchmark_sha256: str | None = None, tolerance: float = 1e-9,
) -> LearningHistoryAnalysis:
    """Compare outcomes only within identical benchmark fingerprints."""
    import math
    if not isinstance(records, (tuple, list)):
        raise TypeError("records must be a tuple or list of LearningCycleRecord")
    if (not isinstance(tolerance, (int, float)) or isinstance(tolerance, bool)
            or not math.isfinite(float(tolerance)) or tolerance < 0):
        raise ValueError("tolerance must be a finite non-negative number")
    if benchmark_sha256 is not None and (
        not isinstance(benchmark_sha256, str) or not _HEX.fullmatch(benchmark_sha256)
    ):
        raise ValueError("benchmark_sha256 must be a SHA-256 digest")
    if any(not isinstance(item, LearningCycleRecord) for item in records):
        raise TypeError("history contains an invalid learning cycle record")
    ordered = tuple(sorted(records, key=lambda item: (item.created_at, item.cycle_id)))
    if benchmark_sha256 is not None:
        ordered = tuple(item for item in ordered if item.benchmark_sha256 == benchmark_sha256)

    grouped: dict[str, list[LearningCycleRecord]] = {}
    for record in ordered:
        grouped.setdefault(record.benchmark_sha256, []).append(record)

    trends = []
    improved_total = regressed_total = 0
    for fingerprint, cycles in sorted(grouped.items()):
        improved = regressed = 0
        candidates = []
        for record in cycles:
            try:
                base_accuracy = float(record.baseline_metrics["action_accuracy"])
                candidate_accuracy = float(record.candidate_metrics["action_accuracy"])
                base_mae = float(record.baseline_metrics["value_mae"])
                candidate_mae = float(record.candidate_metrics["value_mae"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("learning history contains incomplete evaluation metrics") from exc
            values = (base_accuracy, candidate_accuracy, base_mae, candidate_mae)
            if not all(math.isfinite(value) for value in values):
                raise ValueError("learning history contains non-finite evaluation metrics")
            accuracy_delta = candidate_accuracy - base_accuracy
            mae_delta = candidate_mae - base_mae
            if accuracy_delta > tolerance or mae_delta < -tolerance:
                improved += 1
            if accuracy_delta < -tolerance or mae_delta > tolerance:
                regressed += 1
            if record.status == "candidate_registered":
                candidates.append((candidate_accuracy, candidate_mae, record.candidate_version))
        latest = cycles[-1]
        if candidates:
            best_accuracy, best_mae, best_version = sorted(
                candidates, key=lambda row: (-row[0], row[1], row[2])
            )[0]
        else:
            best_accuracy, best_mae, best_version = 0.0, 0.0, ""
        improved_total += improved
        regressed_total += regressed
        trends.append(BenchmarkLearningTrend(
            benchmark_sha256=fingerprint, cycles=len(cycles),
            improved_cycles=improved, regressed_cycles=regressed,
            latest_cycle_id=latest.cycle_id,
            latest_candidate_version=latest.candidate_version,
            latest_status=latest.status,
            best_candidate_version=best_version,
            best_action_accuracy=best_accuracy, best_value_mae=best_mae,
        ))
    return LearningHistoryAnalysis(
        total_cycles=len(ordered),
        registered_cycles=sum(item.status == "candidate_registered" for item in ordered),
        rejected_cycles=sum(item.status == "candidate_rejected" for item in ordered),
        improved_cycles=improved_total, regressed_cycles=regressed_total,
        benchmark_trends=tuple(trends),
        latest_cycle_id=ordered[-1].cycle_id if ordered else None,
        latest_status=ordered[-1].status if ordered else None,
    )



@dataclass(frozen=True)
class LearningDecisionGuidance:
    """Conservative next-step guidance; never changes the active model."""
    action: str
    reason: str
    benchmark_sha256: str | None
    candidate_version: str | None
    requires_human_approval: bool


def recommend_learning_action(records, *, benchmark_sha256: str) -> LearningDecisionGuidance:
    """Translate same-benchmark history into a bounded training decision."""
    analysis = analyze_learning_history(records, benchmark_sha256=benchmark_sha256)
    matching = tuple(item for item in sorted(records, key=lambda row: (row.created_at, row.cycle_id))
                     if item.benchmark_sha256 == benchmark_sha256)
    if not matching:
        return LearningDecisionGuidance("collect_more_evidence",
            "No prior cycle uses this exact benchmark fingerprint; do not infer a trend.",
            benchmark_sha256, None, True)
    latest = matching[-1]
    if latest.status == "candidate_rejected":
        return LearningDecisionGuidance("retain_active_and_investigate",
            "The latest candidate was rejected. Inspect rejection reasons and change the experiment before retrying.",
            benchmark_sha256, None, True)
    trend = analysis.benchmark_trends[0] if analysis.benchmark_trends else None
    if trend is not None and trend.regressed_cycles > trend.improved_cycles:
        return LearningDecisionGuidance("pause_and_review_regressions",
            "Regressions outnumber improvements on this benchmark. Preserve the active model and review history.",
            benchmark_sha256, trend.best_candidate_version or None, True)
    if trend is not None and trend.best_candidate_version:
        return LearningDecisionGuidance("submit_registered_candidate_for_review",
            "A registered candidate is available on this exact benchmark. Registration is not activation.",
            benchmark_sha256, trend.best_candidate_version, True)
    return LearningDecisionGuidance("retain_active_and_collect_evidence",
        "No registered candidate is supported by this benchmark history.",
        benchmark_sha256, None, True)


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
