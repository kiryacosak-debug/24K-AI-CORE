"""Tenant-isolated durable storage for rights-cleared visual experience features."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Sequence

import torch
from torch import Tensor

from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.data.multimodal_experiences import VisualFeatureRecord


class SQLiteVisualFeatureStore:
    """Append-only visual feature store with tenant and payload-integrity checks."""

    def __init__(self, database_path: str | Path, *, timeout: float = 10.0) -> None:
        raw_path = str(database_path)
        if not raw_path or raw_path == ":memory:":
            raise ValueError("a durable visual feature store requires a filesystem database path")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError("timeout must be positive")
        self.database_path = str(Path(raw_path).expanduser())
        self.timeout = float(timeout)
        Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS cognitive_visual_features (
                    tenant_id TEXT NOT NULL,
                    example_id TEXT NOT NULL,
                    branch TEXT NOT NULL,
                    source TEXT NOT NULL,
                    license_id TEXT NOT NULL,
                    rights_verified INTEGER NOT NULL CHECK (rights_verified = 1),
                    shape_json TEXT NOT NULL,
                    payload BLOB NOT NULL,
                    payload_sha256 TEXT NOT NULL,
                    PRIMARY KEY (tenant_id, example_id, branch)
                )
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_visual_features_example
                ON cognitive_visual_features (tenant_id, example_id)
            """)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database_path, timeout=self.timeout)
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA journal_mode = WAL")
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _tenant(context: PrincipalContext) -> str:
        if not isinstance(context, PrincipalContext):
            raise TypeError("authenticated PrincipalContext is required")
        require_same_tenant(context.tenant.tenant_id, context)
        return context.tenant.tenant_id

    @staticmethod
    def _payload(tensor: Tensor) -> tuple[str, bytes, str]:
        value = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
        shape = json.dumps(list(value.shape), separators=(",", ":"))
        payload = value.view(torch.uint8).numpy().tobytes()
        return shape, payload, hashlib.sha256(payload).hexdigest()

    def append(self, record: VisualFeatureRecord, *, context: PrincipalContext) -> None:
        self.append_many((record,), context=context)

    def append_many(
        self, records: Sequence[VisualFeatureRecord], *, context: PrincipalContext,
    ) -> int:
        tenant = self._tenant(context)
        if not records:
            raise ValueError("records must be non-empty")
        if any(not isinstance(item, VisualFeatureRecord) for item in records):
            raise TypeError("records must contain VisualFeatureRecord items")
        ids = [item.example_id for item in records]
        if len(ids) != len(set(ids)):
            raise ValueError("visual record example IDs must be unique")
        rows = []
        for record in records:
            if record.rights_verified is not True or not record.source or not record.license_id:
                raise PermissionError("visual persistence requires verified rights and provenance")
            for branch, tensor in record.features.items():
                shape, payload, digest = self._payload(tensor)
                rows.append((
                    tenant, record.example_id, branch, record.source, record.license_id,
                    1, shape, sqlite3.Binary(payload), digest,
                ))
        try:
            with self._connect() as connection:
                connection.executemany("""
                    INSERT INTO cognitive_visual_features
                    (tenant_id, example_id, branch, source, license_id, rights_verified,
                     shape_json, payload, payload_sha256)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, rows)
        except sqlite3.IntegrityError as exc:
            raise ValueError("visual experience already exists for this tenant and branch") from exc
        return len(records)

    def load(
        self, *, context: PrincipalContext, example_ids: Sequence[str] | None = None,
    ) -> tuple[VisualFeatureRecord, ...]:
        tenant = self._tenant(context)
        if example_ids is not None:
            if not example_ids or any(not isinstance(item, str) or not item for item in example_ids):
                raise ValueError("example_ids must be a non-empty sequence of IDs")
            if len(example_ids) != len(set(example_ids)):
                raise ValueError("example_ids must be unique")
        with self._connect() as connection:
            if example_ids is None:
                rows = connection.execute("""
                    SELECT example_id, branch, source, license_id, rights_verified,
                           shape_json, payload, payload_sha256
                    FROM cognitive_visual_features
                    WHERE tenant_id = ? ORDER BY example_id, branch
                """, (tenant,)).fetchall()
            else:
                placeholders = ",".join("?" for _ in example_ids)
                rows = connection.execute(f"""
                    SELECT example_id, branch, source, license_id, rights_verified,
                           shape_json, payload, payload_sha256
                    FROM cognitive_visual_features
                    WHERE tenant_id = ? AND example_id IN ({placeholders})
                    ORDER BY example_id, branch
                """, (tenant, *example_ids)).fetchall()
        grouped: dict[str, dict[str, Tensor]] = {}
        metadata: dict[str, tuple[str, str]] = {}
        for example_id, branch, source, license_id, rights, shape_json, payload, digest in rows:
            if rights != 1:
                raise PermissionError("stored visual experience lacks verified rights")
            actual = hashlib.sha256(payload).hexdigest()
            if actual != digest:
                raise RuntimeError("stored visual feature payload failed SHA256 integrity check")
            shape = json.loads(shape_json)
            if not isinstance(shape, list) or not shape or any(type(dim) is not int or dim <= 0 for dim in shape):
                raise RuntimeError("stored visual feature shape metadata is invalid")
            expected_bytes = 4
            for dim in shape:
                expected_bytes *= dim
            if len(payload) != expected_bytes:
                raise RuntimeError("stored visual feature payload length does not match shape")
            tensor = torch.frombuffer(bytearray(payload), dtype=torch.float32).reshape(shape).clone()
            if not bool(torch.isfinite(tensor).all()):
                raise RuntimeError("stored visual feature payload contains non-finite values")
            pair = (source, license_id)
            if example_id in metadata and metadata[example_id] != pair:
                raise RuntimeError("visual branches for one experience have inconsistent provenance")
            metadata[example_id] = pair
            grouped.setdefault(example_id, {})[branch] = tensor
        if example_ids is not None and set(grouped) != set(example_ids):
            missing = sorted(set(example_ids) - set(grouped))
            raise KeyError(f"visual features are missing for experience IDs: {missing}")
        return tuple(
            VisualFeatureRecord(
                example_id=example_id, features=grouped[example_id],
                source=metadata[example_id][0], license_id=metadata[example_id][1],
                rights_verified=True,
            )
            for example_id in sorted(grouped)
        )

    def count(self, *, context: PrincipalContext) -> int:
        tenant = self._tenant(context)
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(DISTINCT example_id) FROM cognitive_visual_features WHERE tenant_id = ?",
                (tenant,),
            ).fetchone()
        return int(row[0])
