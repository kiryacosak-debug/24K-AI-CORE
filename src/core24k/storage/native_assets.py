"""Tenant-scoped SQLite asset adapter for native inference inputs and outputs.

Uploaded references are read through PrivateAssetService (authorization,
integrity checks and image sanitization). Generated tensors are stored as
checksummed, tenant-scoped SQLite blobs. No public URLs or shared filesystem
paths are exposed as asset identifiers.
"""
from __future__ import annotations

import hashlib
import io
import json
import sqlite3
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import torch
from PIL import Image
from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.jobs.native_backend import PrivateAssetStore
from core24k.storage.private_assets import PrivateAssetService


class SQLiteNativeAssetStore(PrivateAssetStore):
    """Durable private tensor outputs plus authorized reference-image loading."""

    MAX_BLOB_BYTES = 512 * 1024 * 1024
    MAX_IMAGE_PIXELS = 40_000_000
    MAX_VIDEO_FRAMES = 240

    def __init__(
        self,
        *,
        database_path: str | Path,
        references: PrivateAssetService,
        context: PrincipalContext,
    ) -> None:
        if not isinstance(references, PrivateAssetService):
            raise TypeError("references must be the authorized PrivateAssetService")
        if not isinstance(context, PrincipalContext):
            raise TypeError("context must be an authenticated PrincipalContext")
        self.database_path = str(Path(database_path).expanduser())
        if self.database_path == ":memory:":
            raise ValueError("native asset storage requires a durable SQLite file")
        Path(self.database_path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        self.references = references
        self.context = context
        self.tenant_id = context.tenant.tenant_id
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.database_path, timeout=30, isolation_level=None)
        db.execute("PRAGMA busy_timeout = 30000")
        db.execute("PRAGMA foreign_keys = ON")
        return db

    def _initialize(self) -> None:
        with self._connect() as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.execute("""
                CREATE TABLE IF NOT EXISTS native_assets (
                    asset_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    kind TEXT NOT NULL CHECK(kind IN ('image_tensor','video_tensor')),
                    payload BLOB NOT NULL,
                    sha256 TEXT NOT NULL,
                    fps INTEGER,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            db.execute(
                "CREATE INDEX IF NOT EXISTS native_assets_tenant_idx "
                "ON native_assets(tenant_id, asset_id)"
            )

    @staticmethod
    def _uuid(asset_ref: str) -> str:
        try:
            return str(UUID(asset_ref))
        except (ValueError, TypeError, AttributeError) as exc:
            raise PermissionError("asset is private or unavailable") from exc

    @staticmethod
    def _decode_image(content: bytes) -> torch.Tensor:
        with Image.open(io.BytesIO(content)) as image:
            image.load()
            rgb = image.convert("RGB")
            width, height = rgb.size
            if width <= 0 or height <= 0 or width * height > SQLiteNativeAssetStore.MAX_IMAGE_PIXELS:
                raise ValueError("reference image dimensions exceed native inference limits")
            import numpy as np
            pixels = np.asarray(rgb, dtype=np.float32).copy() / 127.5 - 1.0
        return torch.from_numpy(pixels).permute(2, 0, 1).contiguous()

    @staticmethod
    def _tensor_blob(value: torch.Tensor, *, kind: str) -> bytes:
        if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
            raise TypeError("native asset must be a dense torch.Tensor")
        tensor = value.detach().to(device="cpu").contiguous()
        if tensor.numel() == 0 or not bool(torch.isfinite(tensor).all()):
            raise ValueError("native asset tensor must be non-empty and finite")
        if kind == "image_tensor":
            if tensor.ndim != 3 or tensor.shape[0] != 3:
                raise ValueError("saved image must have shape [3,height,width]")
            if tensor.shape[1] * tensor.shape[2] > SQLiteNativeAssetStore.MAX_IMAGE_PIXELS:
                raise ValueError("saved image exceeds pixel limit")
        elif kind == "video_tensor":
            if tensor.ndim != 4 or tensor.shape[1] != 3:
                raise ValueError("saved video must have shape [frames,3,height,width]")
            if tensor.shape[0] > SQLiteNativeAssetStore.MAX_VIDEO_FRAMES:
                raise ValueError("saved video exceeds frame limit")
            if tensor.shape[0] < 1 or tensor.shape[2] * tensor.shape[3] > SQLiteNativeAssetStore.MAX_IMAGE_PIXELS:
                raise ValueError("saved video dimensions are invalid")
        buffer = io.BytesIO()
        torch.save({"format": "24k-native-tensor-v1", "kind": kind, "tensor": tensor}, buffer)
        payload = buffer.getvalue()
        if len(payload) > SQLiteNativeAssetStore.MAX_BLOB_BYTES:
            raise ValueError("native asset exceeds storage byte limit")
        return payload

    def _save(self, tensor: torch.Tensor, *, kind: str, fps: int | None = None) -> str:
        payload = self._tensor_blob(tensor, kind=kind)
        asset_id = str(uuid4())
        digest = hashlib.sha256(payload).hexdigest()
        with self._connect() as db:
            db.execute(
                "INSERT INTO native_assets(asset_id,tenant_id,kind,payload,sha256,fps) "
                "VALUES(?,?,?,?,?,?)",
                (asset_id, self.tenant_id, kind, sqlite3.Binary(payload), digest, fps),
            )
        return asset_id

    def _load_generated(self, asset_ref: str, *, kind: str) -> torch.Tensor | None:
        asset_id = self._uuid(asset_ref)
        with self._connect() as db:
            row = db.execute(
                "SELECT kind,payload,sha256 FROM native_assets WHERE asset_id=? AND tenant_id=?",
                (asset_id, self.tenant_id),
            ).fetchone()
        if row is None:
            return None
        stored_kind, payload, expected_hash = row
        if stored_kind != kind:
            raise ValueError("asset type does not match requested native input")
        raw = bytes(payload)
        if len(raw) > self.MAX_BLOB_BYTES or hashlib.sha256(raw).hexdigest() != expected_hash:
            raise PermissionError("stored native asset failed integrity validation")
        try:
            decoded = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        except Exception as exc:
            raise ValueError("stored native asset cannot be safely decoded") from exc
        if (
            not isinstance(decoded, dict)
            or decoded.get("format") != "24k-native-tensor-v1"
            or decoded.get("kind") != kind
            or not isinstance(decoded.get("tensor"), torch.Tensor)
        ):
            raise ValueError("stored native asset has an unsupported format")
        tensor = decoded["tensor"]
        if tensor.layout != torch.strided or tensor.numel() == 0 or not bool(torch.isfinite(tensor).all()):
            raise ValueError("stored native tensor is invalid")
        return tensor

    def load_image(self, asset_ref: str, *, tenant_id: str) -> torch.Tensor:
        if tenant_id != self.tenant_id:
            raise PermissionError("asset is private or unavailable")
        require_same_tenant(tenant_id, self.context)
        # Native outputs can be used as future edit references.
        generated = self._load_generated(asset_ref, kind="image_tensor")
        if generated is not None:
            return generated
        # Uploaded face/pose/body references remain governed by the profile
        # asset service; its tenant, owner, checksum and image validation gates
        # are not bypassed by this adapter.
        _record, content = self.references.read_private_asset(asset_ref, self.context)
        return self._decode_image(content)

    def save_image(self, image: torch.Tensor, *, tenant_id: str) -> str:
        if tenant_id != self.tenant_id:
            raise PermissionError("asset is private or unavailable")
        require_same_tenant(tenant_id, self.context)
        return self._save(image, kind="image_tensor")

    def save_video(self, frames: torch.Tensor, *, fps: int, tenant_id: str) -> str:
        if tenant_id != self.tenant_id:
            raise PermissionError("asset is private or unavailable")
        require_same_tenant(tenant_id, self.context)
        if type(fps) is not int or not 1 <= fps <= 120:
            raise ValueError("fps must be an integer between 1 and 120")
        return self._save(frames, kind="video_tensor", fps=fps)
