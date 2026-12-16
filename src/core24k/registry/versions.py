"""Persistent, tenant-scoped registry for promoted cognitive model versions."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import PurePosixPath
from threading import RLock
from typing import Any, Callable, ContextManager, Mapping, Protocol

from core24k.auth.session import PrincipalContext
from core24k.training.promotion import PromotionResult, state_dict_sha256

ConnectionFactory = Callable[[], ContextManager[Any]]
_HEX = re.compile(r"^[0-9a-f]{64}$")
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_VERSION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.+_-]{0,63}$")
_UNSET = object()


class ConcurrentActivationError(RuntimeError):
    """Raised when an activation's expected active version is stale."""



@dataclass(frozen=True)
class CognitiveModelVersion:
    tenant_id: str
    model_id: str
    version: str
    architecture_id: str
    architecture_revision: str
    checkpoint_sha256: str
    artifact_ref: str
    baseline_metrics: Mapping[str, Any]
    candidate_metrics: Mapping[str, Any]
    baseline_sha256: str
    candidate_sha256: str
    created_by: str
    created_at: str
    approved: bool = True


@dataclass(frozen=True)
class ModelActivation:
    tenant_id: str
    model_id: str
    previous_version: str | None
    active_version: str
    action: str
    reason: str
    actor_subject: str
    created_at: str


class CognitiveModelVersionRepository(Protocol):
    def register_promoted(self, model_id: str, version: str, artifact_ref: str,
                          checkpoint_sha256: str, promotion: PromotionResult,
                          context: PrincipalContext) -> CognitiveModelVersion: ...
    def activate(self, model_id: str, version: str, *, reason: str,
                 context: PrincipalContext,
                 expected_active_version: str | None | object = _UNSET) -> ModelActivation: ...
    def rollback(self, model_id: str, target_version: str, *, reason: str,
                 context: PrincipalContext,
                 expected_active_version: str | None | object = _UNSET) -> ModelActivation: ...
    def get_active(self, model_id: str, context: PrincipalContext) -> CognitiveModelVersion: ...
    def list_versions(self, model_id: str, context: PrincipalContext) -> tuple[CognitiveModelVersion, ...]: ...
    def history(self, model_id: str, context: PrincipalContext) -> tuple[ModelActivation, ...]: ...


def _validate_registration(model_id: str, version: str, artifact_ref: str,
                           checkpoint_sha256: str, promotion: PromotionResult,
                           context: PrincipalContext) -> CognitiveModelVersion:
    if not isinstance(model_id, str) or not _ID.fullmatch(model_id):
        raise ValueError("model_id must be a bounded identifier")
    if not isinstance(version, str) or not _VERSION.fullmatch(version):
        raise ValueError("version must be a bounded version identifier")
    if not isinstance(artifact_ref, str) or not artifact_ref or len(artifact_ref) > 1024:
        raise ValueError("artifact_ref must be a non-empty storage reference")
    path = PurePosixPath(artifact_ref)
    if path.is_absolute() or ".." in path.parts or "://" in artifact_ref or any(ord(c) < 32 for c in artifact_ref):
        raise ValueError("artifact_ref must be a private relative storage key, not a URL or path traversal")
    if not isinstance(checkpoint_sha256, str) or not _HEX.fullmatch(checkpoint_sha256):
        raise ValueError("checkpoint_sha256 must identify the serialized checkpoint bytes")
    if not isinstance(promotion, PromotionResult):
        raise TypeError("promotion must be a PromotionResult")
    if not promotion.promoted or promotion.reasons:
        raise PermissionError("only a candidate that passed promotion gates can be registered")
    if not _HEX.fullmatch(promotion.baseline_sha256) or not _HEX.fullmatch(promotion.candidate_sha256):
        raise ValueError("promotion state hashes must be SHA-256 digests")
    if state_dict_sha256(promotion.active_model) != promotion.candidate_sha256:
        raise PermissionError("promoted model weights do not match the candidate state hash")
    if promotion.baseline.examples <= 0 or promotion.candidate.examples != promotion.baseline.examples:
        raise ValueError("promotion must contain matching non-empty held-out evaluations")
    model = promotion.active_model
    architecture_id = getattr(model, "architecture_id", None)
    architecture_revision = getattr(model, "architecture_revision", None)
    if not isinstance(architecture_id, str) or not architecture_id or not isinstance(architecture_revision, str) or not architecture_revision:
        raise ValueError("promoted model architecture identity is incomplete")

    def metrics(value: Any) -> dict[str, Any]:
        return {
            "examples": int(value.examples),
            "action_accuracy": float(value.action_accuracy),
            "value_mae": float(value.value_mae),
            "value_rmse": float(value.value_rmse),
            "per_action_accuracy": [
                {"action": str(a), "accuracy": float(score), "count": int(count)}
                for a, score, count in value.per_action_accuracy
            ],
        }

    return CognitiveModelVersion(
        tenant_id=context.tenant.tenant_id, model_id=model_id, version=version,
        architecture_id=architecture_id, architecture_revision=architecture_revision,
        checkpoint_sha256=checkpoint_sha256, artifact_ref=artifact_ref,
        baseline_metrics=metrics(promotion.baseline), candidate_metrics=metrics(promotion.candidate),
        baseline_sha256=promotion.baseline_sha256, candidate_sha256=promotion.candidate_sha256,
        created_by=context.principal.user_id, created_at=datetime.now(timezone.utc).isoformat(),
    )


def _activation(model_id: str, version: str, reason: str, context: PrincipalContext,
                previous: str | None, action: str) -> ModelActivation:
    if not isinstance(model_id, str) or not _ID.fullmatch(model_id):
        raise ValueError("model_id must be a bounded identifier")
    if not isinstance(version, str) or not _VERSION.fullmatch(version):
        raise ValueError("version must be a bounded version identifier")
    if not isinstance(reason, str) or not reason.strip() or len(reason) > 256:
        raise ValueError("activation reason must be non-empty and at most 256 characters")
    return ModelActivation(
        tenant_id=context.tenant.tenant_id, model_id=model_id,
        previous_version=previous, active_version=version, action=action,
        reason=reason, actor_subject=context.principal.user_id,
        created_at=datetime.now(timezone.utc).isoformat(),
    )


class InMemoryCognitiveModelVersionRepository:
    """Deterministic test adapter; production deployments use PostgreSQL."""
    def __init__(self) -> None:
        self._versions: dict[tuple[str, str, str], CognitiveModelVersion] = {}
        self._active: dict[tuple[str, str], str] = {}
        self._events: dict[tuple[str, str], list[ModelActivation]] = {}
        self._lock = RLock()

    def register_promoted(self, model_id, version, artifact_ref, checkpoint_sha256, promotion, context):
        record = _validate_registration(model_id, version, artifact_ref, checkpoint_sha256, promotion, context)
        key = (record.tenant_id, model_id, version)
        with self._lock:
            if key in self._versions:
                raise ValueError("model version is already registered")
            self._versions[key] = record
        return record

    def _activate(self, model_id, version, reason, context, action,
                  expected_active_version=_UNSET):
        key = (context.tenant.tenant_id, model_id)
        with self._lock:
            record = self._versions.get((*key, version))
            if record is None or not record.approved:
                raise LookupError("approved model version is unavailable")
            previous = self._active.get(key)
            if expected_active_version is not _UNSET and previous != expected_active_version:
                raise ConcurrentActivationError(
                    f"active version changed: expected {expected_active_version!r}, found {previous!r}"
                )
            event = _activation(model_id, version, reason, context, previous, action)
            self._active[key] = version
            self._events.setdefault(key, []).append(event)
            return event

    def activate(self, model_id, version, *, reason, context,
                 expected_active_version=_UNSET):
        return self._activate(
            model_id, version, reason, context, "activate", expected_active_version,
        )

    def rollback(self, model_id, target_version, *, reason, context,
                 expected_active_version=_UNSET):
        return self._activate(
            model_id, target_version, reason, context, "rollback", expected_active_version,
        )

    def get_active(self, model_id, context):
        key = (context.tenant.tenant_id, model_id)
        with self._lock:
            version = self._active.get(key)
            if version is None:
                raise LookupError("no active model version")
            return self._versions[(key[0], key[1], version)]

    def list_versions(self, model_id, context):
        with self._lock:
            return tuple(sorted(
                (v for (tenant, mid, _), v in self._versions.items()
                 if tenant == context.tenant.tenant_id and mid == model_id),
                key=lambda v: v.created_at,
            ))

    def history(self, model_id, context):
        with self._lock:
            return tuple(self._events.get((context.tenant.tenant_id, model_id), ()))


class PostgresCognitiveModelVersionRepository:
    """PostgreSQL implementation; database RLS is the tenant security boundary."""
    def __init__(self, connection_factory: ConnectionFactory) -> None:
        self._connection_factory = connection_factory

    @staticmethod
    def _tenant(cursor: Any, context: PrincipalContext) -> None:
        cursor.execute("SELECT set_config('app.tenant_id', %s, true)", (context.tenant.tenant_id,))

    @staticmethod
    def _record(row: Any) -> CognitiveModelVersion:
        def obj(value):
            return value if isinstance(value, dict) else json.loads(value)
        return CognitiveModelVersion(
            tenant_id=str(row[0]), model_id=str(row[1]), version=str(row[2]),
            architecture_id=str(row[3]), architecture_revision=str(row[4]),
            checkpoint_sha256=str(row[5]), artifact_ref=str(row[6]),
            baseline_metrics=obj(row[7]), candidate_metrics=obj(row[8]),
            baseline_sha256=str(row[9]), candidate_sha256=str(row[10]),
            created_by=str(row[11]), created_at=row[12].isoformat(),
            approved=bool(row[13]),
        )

    _VERSION_COLUMNS = """tenant_id, model_id, version, architecture_id,
        architecture_revision, checkpoint_sha256, artifact_ref, baseline_metrics,
        candidate_metrics, baseline_sha256, candidate_sha256, created_by, created_at, approved"""
    _VERSION_COLUMNS_V = """v.tenant_id, v.model_id, v.version, v.architecture_id,
        v.architecture_revision, v.checkpoint_sha256, v.artifact_ref, v.baseline_metrics,
        v.candidate_metrics, v.baseline_sha256, v.candidate_sha256, v.created_by, v.created_at, v.approved"""

    def register_promoted(self, model_id, version, artifact_ref, checkpoint_sha256, promotion, context):
        record = _validate_registration(model_id, version, artifact_ref, checkpoint_sha256, promotion, context)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._tenant(cursor, context)
                    cursor.execute(
                        f"""INSERT INTO core_cognitive_model_versions
                        ({self._VERSION_COLUMNS})
                        VALUES (%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb,%s,%s,%s,%s,TRUE)
                        RETURNING {self._VERSION_COLUMNS}""",
                        (record.tenant_id, record.model_id, record.version,
                         record.architecture_id, record.architecture_revision,
                         record.checkpoint_sha256, record.artifact_ref,
                         json.dumps(dict(record.baseline_metrics)),
                         json.dumps(dict(record.candidate_metrics)),
                         record.baseline_sha256, record.candidate_sha256,
                         record.created_by, datetime.fromisoformat(record.created_at)),
                    )
                    return self._record(cursor.fetchone())

    def _activate(self, model_id, version, reason, context, action,
                  expected_active_version=_UNSET):
        proposed = _activation(model_id, version, reason, context, None, action)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._tenant(cursor, context)
                    cursor.execute(
                        "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                        (context.tenant.tenant_id + "\x1f" + model_id,),
                    )
                    cursor.execute(
                        """SELECT version FROM core_cognitive_model_versions
                        WHERE model_id=%s AND version=%s AND approved=TRUE FOR SHARE""",
                        (model_id, version),
                    )
                    if cursor.fetchone() is None:
                        raise LookupError("approved model version is unavailable")
                    cursor.execute(
                        """SELECT active_version FROM core_cognitive_model_active
                        WHERE tenant_id=%s AND model_id=%s FOR UPDATE""",
                        (context.tenant.tenant_id, model_id),
                    )
                    row = cursor.fetchone()
                    previous = str(row[0]) if row is not None else None
                    if expected_active_version is not _UNSET and previous != expected_active_version:
                        raise ConcurrentActivationError(
                            f"active version changed: expected {expected_active_version!r}, found {previous!r}"
                        )
                    if previous is None:
                        cursor.execute(
                            """INSERT INTO core_cognitive_model_active
                            (tenant_id, model_id, active_version, updated_by, updated_at)
                            VALUES (%s,%s,%s,%s,%s)""",
                            (context.tenant.tenant_id, model_id, version,
                             context.principal.user_id, datetime.fromisoformat(proposed.created_at)),
                        )
                    else:
                        cursor.execute(
                            """UPDATE core_cognitive_model_active
                            SET active_version=%s, updated_by=%s, updated_at=%s
                            WHERE tenant_id=%s AND model_id=%s""",
                            (version, context.principal.user_id,
                             datetime.fromisoformat(proposed.created_at),
                             context.tenant.tenant_id, model_id),
                        )
                    event = _activation(model_id, version, reason, context, previous, action)
                    cursor.execute(
                        """INSERT INTO core_cognitive_model_activation_events
                        (tenant_id, model_id, previous_version, active_version,
                         action, reason, actor_subject, created_at)
                        VALUES (%s,%s,%s,%s,%s,%s,%s,%s)""",
                        (event.tenant_id, event.model_id, event.previous_version,
                         event.active_version, event.action, event.reason,
                         event.actor_subject, datetime.fromisoformat(event.created_at)),
                    )
                    return event

    def activate(self, model_id, version, *, reason, context,
                 expected_active_version=_UNSET):
        return self._activate(
            model_id, version, reason, context, "activate", expected_active_version,
        )

    def rollback(self, model_id, target_version, *, reason, context,
                 expected_active_version=_UNSET):
        return self._activate(
            model_id, target_version, reason, context, "rollback", expected_active_version,
        )

    def get_active(self, model_id, context):
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._tenant(cursor, context)
                    cursor.execute(
                        f"""SELECT {self._VERSION_COLUMNS_V}
                        FROM core_cognitive_model_active a
                        JOIN core_cognitive_model_versions v
                          ON v.tenant_id=a.tenant_id AND v.model_id=a.model_id
                         AND v.version=a.active_version
                        WHERE a.model_id=%s AND v.approved=TRUE""",
                        (model_id,),
                    )
                    row = cursor.fetchone()
                    if row is None:
                        raise LookupError("no active model version")
                    return self._record(row)

    def list_versions(self, model_id, context):
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._tenant(cursor, context)
                    cursor.execute(
                        f"""SELECT {self._VERSION_COLUMNS} FROM core_cognitive_model_versions
                        WHERE model_id=%s ORDER BY created_at, version""",
                        (model_id,),
                    )
                    return tuple(self._record(row) for row in cursor.fetchall())

    def history(self, model_id, context):
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._tenant(cursor, context)
                    cursor.execute(
                        """SELECT tenant_id, model_id, previous_version, active_version,
                        action, reason, actor_subject, created_at
                        FROM core_cognitive_model_activation_events
                        WHERE model_id=%s ORDER BY event_id""",
                        (model_id,),
                    )
                    return tuple(ModelActivation(
                        tenant_id=str(r[0]), model_id=str(r[1]),
                        previous_version=str(r[2]) if r[2] is not None else None,
                        active_version=str(r[3]), action=str(r[4]), reason=str(r[5]),
                        actor_subject=str(r[6]), created_at=r[7].isoformat(),
                    ) for r in cursor.fetchall())
