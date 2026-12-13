"""SQLite composition for durable single-host private profile/reference storage."""
from __future__ import annotations

from pathlib import Path

from core24k.profiles.store import ProfileRepository
from core24k.storage.private_assets import PrivateAssetService
from core24k.storage.sqlite_adapters import (
    SQLiteAssetMetadataRepository,
    SQLitePrivateObjectStore,
    SQLitePrivateStorage,
    SQLiteProfileRepository,
)


def build_sqlite_private_asset_service(
    database_path: str | Path,
) -> tuple[ProfileRepository, PrivateAssetService]:
    """Return durable profile and private asset services sharing one SQLite DB."""
    storage = SQLitePrivateStorage(database_path)
    profiles = SQLiteProfileRepository(storage)
    service = PrivateAssetService(
        profiles=profiles,
        objects=SQLitePrivateObjectStore(storage),
        metadata=SQLiteAssetMetadataRepository(storage),
    )
    return profiles, service
