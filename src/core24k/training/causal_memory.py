"""Append-only memory of learning interventions and their measured outcomes.

A repeated association is a precedent, not proof that an intervention caused
an outcome. Retrieval is restricted to the same tenant, model, intervention
fingerprint, and benchmark fingerprint.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import math
import re
from threading import RLock
from typing import Any, Mapping, Protocol
from uuid import uuid4

from core24k.auth.session import PrincipalContext

_HEX = re.compile(r"^[0-9a-f]{64}$")
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_OUTCOMES = {"improved", "regression", "stable", "incomparable", "uncompared"}


def _canonical(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("intervention parameters must be finite")
        return value
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) and key for key in value):
            raise ValueError("intervention parameter keys must be non-empty strings")
        return {key: _canonical(value[key]) for key in sorted(value)}
    if isinstance(value, (tuple, list)):
        return [_canonical(item) for item in value]
    raise TypeError(f"unsupported intervention parameter type: {type(value).__name__}")


def intervention_fingerprint(parameters: Mapping[str, Any]) -> str:
    if not isinstance(parameters, Mapping) or not parameters:
        raise ValueError("intervention parameters must be a non-empty mapping")
    encoded = json.dumps(_canonical(parameters), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class LearningInterventionRecord:
    event_id: str
    tenant_id: str
    model_id: str
    cycle_id: str
    benchmark_sha256: str
    intervention_sha256: str
    intervention_parameters: Mapping[str, Any]
    baseline_parameters: Mapping[str, Any]
    protocol_sha256: str
    baseline_sha256: str
    candidate_sha256: str
    outcome: str
    action_accuracy_delta: float | None
    value_mae_delta: float | None
    value_rmse_delta: float | None
    action_deltas: Mapping[str, float]
    new_examples: int
    replay_examples: int
    created_by: str
    created_at: str
    previous_event_sha256: str = "0" * 64
    event_sha256: str = ""


@dataclass(frozen=True)
class InterventionPrecedent:
    matching_cycles: int
    improved: int
    regressed: int
    stable: int
    mean_action_accuracy_delta: float | None
    interpretation: str


class CausalLearningMemory(Protocol):
    def append(self, record: LearningInterventionRecord, *, context: PrincipalContext) -> None: ...
    def similar(self, *, context: PrincipalContext, model_id: str,
                benchmark_sha256: str, intervention_sha256: str) -> tuple[LearningInterventionRecord, ...]: ...
    def for_benchmark(self, *, context: PrincipalContext, model_id: str,
                      benchmark_sha256: str) -> tuple[LearningInterventionRecord, ...]: ...


def make_intervention_record(
    *, context: PrincipalContext, model_id: str, cycle_id: str,
    benchmark_sha256: str, intervention_parameters: Mapping[str, Any],
    baseline_parameters: Mapping[str, Any] | None = None,
    protocol_sha256: str | None = None,
    baseline_sha256: str, candidate_sha256: str, outcome: str,
    action_accuracy_delta: float | None = None,
    value_mae_delta: float | None = None,
    value_rmse_delta: float | None = None,
    action_deltas: Mapping[str, float] | None = None,
    new_examples: int = 0, replay_examples: int = 0,
) -> LearningInterventionRecord:
    if not isinstance(context, PrincipalContext):
        raise TypeError("authenticated PrincipalContext is required")
    for name, value in (("model_id", model_id), ("cycle_id", cycle_id)):
        if not isinstance(value, str) or not _ID.fullmatch(value):
            raise ValueError(f"{name} must be a bounded identifier")
    for name, value in (("benchmark_sha256", benchmark_sha256),
                        ("baseline_sha256", baseline_sha256),
                        ("candidate_sha256", candidate_sha256)):
        if not isinstance(value, str) or not _HEX.fullmatch(value):
            raise ValueError(f"{name} must be a SHA-256 digest")
    if outcome not in _OUTCOMES:
        raise ValueError("unsupported intervention outcome")
    if type(new_examples) is not int or new_examples < 0 or type(replay_examples) is not int or replay_examples < 0:
        raise ValueError("example counts must be non-negative integers")
    parameters = _canonical(intervention_parameters)
    baseline_config = _canonical(baseline_parameters or {})
    fingerprint = intervention_fingerprint(parameters)
    if protocol_sha256 is None:
        protocol_sha256 = hashlib.sha256(json.dumps({"benchmark_sha256": benchmark_sha256, "evaluator": "core24k-evaluation-v1"}, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    if not isinstance(protocol_sha256, str) or not _HEX.fullmatch(protocol_sha256):
        raise ValueError("protocol_sha256 must be a SHA-256 digest")
    deltas: dict[str, float] = {}
    for action, value in (action_deltas or {}).items():
        if not isinstance(action, str) or not action:
            raise ValueError("action delta keys must be non-empty strings")
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError("action deltas must be finite")
        deltas[action] = numeric
    scalar_deltas = {}
    for name, value in (("action_accuracy_delta", action_accuracy_delta),
                        ("value_mae_delta", value_mae_delta),
                        ("value_rmse_delta", value_rmse_delta)):
        if value is not None and not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        scalar_deltas[name] = None if value is None else float(value)
    return LearningInterventionRecord(
        event_id=str(uuid4()), tenant_id=context.tenant.tenant_id,
        model_id=model_id, cycle_id=cycle_id, benchmark_sha256=benchmark_sha256,
        intervention_sha256=fingerprint, intervention_parameters=parameters,
        baseline_parameters=baseline_config, protocol_sha256=protocol_sha256,
        baseline_sha256=baseline_sha256, candidate_sha256=candidate_sha256,
        outcome=outcome, action_accuracy_delta=scalar_deltas["action_accuracy_delta"],
        value_mae_delta=scalar_deltas["value_mae_delta"],
        value_rmse_delta=scalar_deltas["value_rmse_delta"],
        action_deltas=deltas, new_examples=new_examples, replay_examples=replay_examples,
        created_by=context.principal.user_id, created_at=datetime.now(timezone.utc).isoformat(),
    )


def intervention_event_fingerprint(record: LearningInterventionRecord, previous_event_sha256: str) -> str:
    if not isinstance(previous_event_sha256, str) or not _HEX.fullmatch(previous_event_sha256):
        raise ValueError("previous event fingerprint must be a SHA-256 digest")
    payload = asdict(record)
    payload.pop("previous_event_sha256", None)
    payload.pop("event_sha256", None)
    payload["previous_event_sha256"] = previous_event_sha256
    encoded = json.dumps(_canonical(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def verify_intervention_history(records: tuple[LearningInterventionRecord, ...]) -> bool:
    previous = "0" * 64
    seen = set()
    for record in records:
        cycle_key = (record.tenant_id, record.model_id, record.cycle_id)
        if cycle_key in seen or record.previous_event_sha256 != previous:
            return False
        if not _HEX.fullmatch(record.event_sha256):
            return False
        if intervention_event_fingerprint(record, previous) != record.event_sha256:
            return False
        seen.add(cycle_key)
        previous = record.event_sha256
    return True


def summarize_precedents(records: tuple[LearningInterventionRecord, ...]) -> InterventionPrecedent:
    if not records:
        return InterventionPrecedent(0, 0, 0, 0, None, "No directly comparable precedent exists.")
    improved = sum(item.outcome == "improved" for item in records)
    regressed = sum(item.outcome == "regression" for item in records)
    stable = sum(item.outcome == "stable" for item in records)
    deltas = [item.action_accuracy_delta for item in records if item.action_accuracy_delta is not None]
    mean = sum(deltas) / len(deltas) if deltas else None
    interpretation = (
        "Repeated outcomes are observational evidence only; they do not establish causation."
    )
    return InterventionPrecedent(len(records), improved, regressed, stable, mean, interpretation)


@dataclass(frozen=True)
class ControlledExperimentProposal:
    proposed_parameters: Mapping[str, Any] | None
    changed_parameter: str | None
    matching_cycles: int
    improved: int
    regressed: int
    mean_action_accuracy_delta: float | None
    requires_human_approval: bool
    recommendation: str


def propose_controlled_experiment(
    current_parameters: Mapping[str, Any],
    records: tuple[LearningInterventionRecord, ...],
    *,
    minimum_repeated_improvements: int = 2,
) -> ControlledExperimentProposal:
    """Suggest one previously tested, single-variable change; never applies it."""
    if not isinstance(current_parameters, Mapping) or not current_parameters:
        raise ValueError("current parameters must be a non-empty mapping")
    if type(minimum_repeated_improvements) is not int or minimum_repeated_improvements < 2:
        raise ValueError("minimum repeated improvements must be at least two")
    current = _canonical(current_parameters)
    grouped: dict[str, list[LearningInterventionRecord]] = {}
    for record in records:
        if record.outcome not in {"improved", "regression", "stable"}:
            continue
        if intervention_fingerprint(record.intervention_parameters) == intervention_fingerprint(current):
            continue
        grouped.setdefault(record.intervention_sha256, []).append(record)

    candidates = []
    for fingerprint, items in grouped.items():
        parameters = _canonical(items[0].intervention_parameters)
        if any(_canonical(item.intervention_parameters) != parameters for item in items):
            continue
        changed = [key for key in set(current) | set(parameters) if current.get(key) != parameters.get(key)]
        if len(changed) != 1:
            continue
        improved = sum(item.outcome == "improved" for item in items)
        regressed = sum(item.outcome == "regression" for item in items)
        deltas = [item.action_accuracy_delta for item in items if item.action_accuracy_delta is not None]
        mean_delta = sum(deltas) / len(deltas) if deltas else None
        if improved < minimum_repeated_improvements or regressed or mean_delta is None or mean_delta <= 0:
            continue
        candidates.append((improved, mean_delta, fingerprint, parameters, changed[0], items))

    if not candidates:
        return ControlledExperimentProposal(
            None, None, 0, 0, 0, None, True,
            "Insufficient repeated, benchmark-matched evidence for a safe single-variable proposal.",
        )
    candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
    improved, mean_delta, _, parameters, changed_key, items = candidates[0]
    return ControlledExperimentProposal(
        proposed_parameters=parameters, changed_parameter=changed_key,
        matching_cycles=len(items), improved=improved, regressed=0,
        mean_action_accuracy_delta=mean_delta, requires_human_approval=True,
        recommendation=(
            "Consider testing this single-variable change in an isolated candidate. "
            "Repeat the same benchmark evaluation; do not activate automatically. "
            "Repeated association is not proof of causation."
        ),
    )


class InMemoryCausalLearningMemory:
    """Tenant-isolated deterministic adapter for tests and local development."""
    def __init__(self) -> None:
        self._lock = RLock()
        self._records: dict[tuple[str, str], LearningInterventionRecord] = {}

    def append(self, record: LearningInterventionRecord, *, context: PrincipalContext) -> None:
        if not isinstance(record, LearningInterventionRecord):
            raise TypeError("record must be a LearningInterventionRecord")
        if record.tenant_id != context.tenant.tenant_id:
            raise PermissionError("intervention memory tenant mismatch")
        with self._lock:
            key = (record.tenant_id, record.event_id)
            if key in self._records or any(
                tenant == record.tenant_id and existing.cycle_id == record.cycle_id
                for (tenant, _), existing in self._records.items()
            ):
                raise ValueError("intervention event or cycle already exists")
            tenant_records = sorted(
                (item for (tenant, _), item in self._records.items() if tenant == record.tenant_id),
                key=lambda item: (item.created_at, item.event_id),
            )
            previous = tenant_records[-1].event_sha256 if tenant_records else "0" * 64
            if tenant_records and not verify_intervention_history(tuple(tenant_records)):
                raise ValueError("existing intervention history integrity check failed")
            sealed = replace(record, previous_event_sha256=previous)
            sealed = replace(sealed, event_sha256=intervention_event_fingerprint(sealed, previous))
            self._records[key] = sealed


    def for_benchmark(self, *, context: PrincipalContext, model_id: str,
                      benchmark_sha256: str) -> tuple[LearningInterventionRecord, ...]:
        if not isinstance(context, PrincipalContext):
            raise TypeError("authenticated PrincipalContext is required")
        if not _ID.fullmatch(model_id) or not _HEX.fullmatch(benchmark_sha256):
            raise ValueError("model_id or benchmark fingerprint is invalid")
        with self._lock:
            return tuple(sorted(
                (record for (tenant, _), record in self._records.items()
                 if tenant == context.tenant.tenant_id and record.model_id == model_id
                 and record.benchmark_sha256 == benchmark_sha256),
                key=lambda item: (item.created_at, item.event_id),
            ))

    def similar(self, *, context: PrincipalContext, model_id: str,
                benchmark_sha256: str, intervention_sha256: str) -> tuple[LearningInterventionRecord, ...]:
        if not isinstance(context, PrincipalContext):
            raise TypeError("authenticated PrincipalContext is required")
        if not _ID.fullmatch(model_id):
            raise ValueError("model_id must be a bounded identifier")
        if not _HEX.fullmatch(benchmark_sha256) or not _HEX.fullmatch(intervention_sha256):
            raise ValueError("fingerprints must be SHA-256 digests")
        with self._lock:
            return tuple(sorted(
                (record for (tenant, _), record in self._records.items()
                 if tenant == context.tenant.tenant_id and record.model_id == model_id
                 and record.benchmark_sha256 == benchmark_sha256
                 and record.intervention_sha256 == intervention_sha256),
                key=lambda item: (item.created_at, item.event_id),
            ))


class PostgresCausalLearningMemory:
    """Append-only PostgreSQL store; RLS enforces tenant isolation."""
    def __init__(self, connection_factory) -> None:
        if not callable(connection_factory):
            raise TypeError("connection_factory must be callable")
        self._connection_factory = connection_factory

    def append(self, record: LearningInterventionRecord, *, context: PrincipalContext) -> None:
        if record.tenant_id != context.tenant.tenant_id:
            raise PermissionError("intervention memory tenant mismatch")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    cursor.execute("SELECT set_config('app.tenant_id', %s, true)", (context.tenant.tenant_id,))
                    cursor.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (context.tenant.tenant_id,))
                    cursor.execute(
                        """SELECT event_sha256 FROM core_learning_intervention_memory
                        WHERE tenant_id=%s ORDER BY created_at DESC, event_id DESC LIMIT 1""",
                        (context.tenant.tenant_id,),
                    )
                    latest = cursor.fetchone()
                    previous = str(latest[0]).strip() if latest else "0" * 64
                    sealed = replace(record, previous_event_sha256=previous)
                    sealed = replace(sealed, event_sha256=intervention_event_fingerprint(sealed, previous))
                    record = sealed
                    cursor.execute(
                        """INSERT INTO core_learning_intervention_memory
                        (event_id, tenant_id, model_id, cycle_id, benchmark_sha256,
                         intervention_sha256, intervention_parameters, baseline_parameters,
                         protocol_sha256, baseline_sha256, candidate_sha256, outcome, action_accuracy_delta, value_mae_delta,
                         value_rmse_delta, action_deltas, new_examples, replay_examples,
                         created_by, created_at, previous_event_sha256, event_sha256)
                        VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb,%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s,%s,%s,%s,%s,%s)""",
                        (record.event_id, record.tenant_id, record.model_id, record.cycle_id,
                         record.benchmark_sha256, record.intervention_sha256,
                         json.dumps(dict(record.intervention_parameters)),
                         json.dumps(dict(record.baseline_parameters)), record.protocol_sha256,
                         record.baseline_sha256, record.candidate_sha256, record.outcome, record.action_accuracy_delta,
                         record.value_mae_delta, record.value_rmse_delta,
                         json.dumps(dict(record.action_deltas)), record.new_examples,
                         record.replay_examples, record.created_by,
                         datetime.fromisoformat(record.created_at), record.previous_event_sha256, record.event_sha256),
                    )


    def for_benchmark(self, *, context: PrincipalContext, model_id: str,
                      benchmark_sha256: str) -> tuple[LearningInterventionRecord, ...]:
        if not isinstance(context, PrincipalContext):
            raise TypeError("authenticated PrincipalContext is required")
        if not _ID.fullmatch(model_id) or not _HEX.fullmatch(benchmark_sha256):
            raise ValueError("model_id or benchmark fingerprint is invalid")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    cursor.execute("SELECT set_config('app.tenant_id', %s, true)", (context.tenant.tenant_id,))
                    cursor.execute(
                        """SELECT event_id, tenant_id, model_id, cycle_id, benchmark_sha256,
                        intervention_sha256, intervention_parameters, baseline_parameters,
                        protocol_sha256, baseline_sha256, candidate_sha256, outcome, action_accuracy_delta, value_mae_delta,
                        value_rmse_delta, action_deltas, new_examples, replay_examples,
                        created_by, created_at, previous_event_sha256, event_sha256
                        FROM core_learning_intervention_memory
                        WHERE tenant_id=%s AND model_id=%s AND benchmark_sha256=%s
                        ORDER BY created_at, event_id""",
                        (context.tenant.tenant_id, model_id, benchmark_sha256),
                    )
                    rows = cursor.fetchall()
        def decode(value):
            return value if isinstance(value, dict) else json.loads(value)
        return tuple(LearningInterventionRecord(
            event_id=str(row[0]), tenant_id=str(row[1]), model_id=str(row[2]),
            cycle_id=str(row[3]), benchmark_sha256=str(row[4]).strip(),
            intervention_sha256=str(row[5]).strip(), intervention_parameters=decode(row[6]),
            baseline_parameters=decode(row[7]), protocol_sha256=str(row[8]).strip(),
            baseline_sha256=str(row[9]).strip(), candidate_sha256=str(row[10]).strip(),
            outcome=str(row[11]), action_accuracy_delta=row[12], value_mae_delta=row[13],
            value_rmse_delta=row[14], action_deltas=decode(row[15]),
            new_examples=int(row[16]), replay_examples=int(row[17]),
            created_by=str(row[18]), created_at=row[19].isoformat(),
            previous_event_sha256=str(row[20]).strip(), event_sha256=str(row[21]).strip(),
        ) for row in rows)

    def similar(self, *, context: PrincipalContext, model_id: str,
                benchmark_sha256: str, intervention_sha256: str) -> tuple[LearningInterventionRecord, ...]:
        if not isinstance(context, PrincipalContext):
            raise TypeError("authenticated PrincipalContext is required")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    cursor.execute("SELECT set_config('app.tenant_id', %s, true)", (context.tenant.tenant_id,))
                    cursor.execute(
                        """SELECT event_id, tenant_id, model_id, cycle_id, benchmark_sha256,
                        intervention_sha256, intervention_parameters, baseline_parameters,
                        protocol_sha256, baseline_sha256, candidate_sha256, outcome,
                        action_accuracy_delta, value_mae_delta, value_rmse_delta,
                        action_deltas, new_examples, replay_examples,
                        created_by, created_at, previous_event_sha256, event_sha256
                        FROM core_learning_intervention_memory
                        WHERE tenant_id=%s AND model_id=%s AND benchmark_sha256=%s
                          AND intervention_sha256=%s
                        ORDER BY created_at, event_id""",
                        (context.tenant.tenant_id, model_id, benchmark_sha256, intervention_sha256),
                    )
                    rows = cursor.fetchall()
        def decode(value):
            return value if isinstance(value, dict) else json.loads(value)
        return tuple(LearningInterventionRecord(
            event_id=str(row[0]), tenant_id=str(row[1]), model_id=str(row[2]),
            cycle_id=str(row[3]), benchmark_sha256=str(row[4]).strip(),
            intervention_sha256=str(row[5]).strip(), intervention_parameters=decode(row[6]),
            baseline_parameters=decode(row[7]), protocol_sha256=str(row[8]).strip(),
            baseline_sha256=str(row[9]).strip(), candidate_sha256=str(row[10]).strip(),
            outcome=str(row[11]), action_accuracy_delta=row[12], value_mae_delta=row[13],
            value_rmse_delta=row[14], action_deltas=decode(row[15]),
            new_examples=int(row[16]), replay_examples=int(row[17]),
            created_by=str(row[18]), created_at=row[19].isoformat(),
            previous_event_sha256=str(row[20]).strip(), event_sha256=str(row[21]).strip(),
        ) for row in rows)
