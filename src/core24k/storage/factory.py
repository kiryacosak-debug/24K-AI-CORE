"""SQLite composition for durable single-host private profile/reference storage."""
from __future__ import annotations

from pathlib import Path

from core24k.storage.private_assets import PrivateAssetService
from core24k.storage.sqlite_adapters import SQLitePrivateStorage


def build_sqlite_private_asset_service(
    database_path: str | Path,
) -> tuple[SQLitePrivateStorage, PrivateAssetService]:
    """Return one durable adapter implementing profiles, objects and metadata."""
    storage = SQLitePrivateStorage(database_path)
    service = PrivateAssetService(
        profiles=storage,
        objects=storage,
        metadata=storage,
    )
    return storage, service
