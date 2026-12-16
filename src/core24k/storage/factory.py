"""Composition roots for durable local and production private asset storage."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, ContextManager

from core24k.audit.postgres import PostgresAuditRepository
from core24k.profiles.store import ProfileRepository
from core24k.storage.postgres_metadata import PostgresAssetMetadataRepository
from core24k.storage.private_assets import PrivateAssetService
from core24k.storage.s3_objects import S3PrivateObjectStore
from core24k.storage.sqlite_adapters import (
    SQLiteAssetMetadataRepository,
    SQLitePrivateObjectStore,
    SQLitePrivateStorage,
    SQLiteProfileRepository,
)


def build_private_asset_service(
    *,
    profiles: ProfileRepository,
    s3_client: Any,
    private_bucket: str,
    connection_factory: Callable[[], ContextManager[Any]],
) -> PrivateAssetService:
    """Compose PostgreSQL metadata/audit with private S3-compatible objects."""
    metadata = PostgresAssetMetadataRepository(connection_factory)
    objects = S3PrivateObjectStore(s3_client, private_bucket)
    audit = PostgresAuditRepository(connection_factory)
    return PrivateAssetService(
        profiles=profiles, objects=objects, metadata=metadata, audit_repository=audit
    )


def build_sqlite_private_asset_service(
    database_path: str | Path,
) -> tuple[ProfileRepository, PrivateAssetService]:
    """Compose durable single-host profile, metadata and private object storage."""
    storage = SQLitePrivateStorage(database_path)
    profiles = SQLiteProfileRepository(storage)
    service = PrivateAssetService(
        profiles=profiles,
        objects=SQLitePrivateObjectStore(storage),
        metadata=SQLiteAssetMetadataRepository(storage),
    )
    return profiles, service
