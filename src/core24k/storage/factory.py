"""Composition root for production private reference asset adapters.

The caller supplies already-configured trusted infrastructure clients. This
module does not read environment variables, provision buckets, or create DB
credentials, keeping secrets and deployment policy in the backend boundary.
"""
from __future__ import annotations

from typing import Any, Callable, ContextManager

from core24k.audit.postgres import PostgresAuditRepository\nfrom core24k.profiles.store import ProfileRepository
from core24k.storage.postgres_metadata import PostgresAssetMetadataRepository
from core24k.storage.private_assets import PrivateAssetService
from core24k.storage.s3_objects import S3PrivateObjectStore


def build_private_asset_service(
    *,
    profiles: ProfileRepository,
    s3_client: Any,
    private_bucket: str,
    connection_factory: Callable[[], ContextManager[Any]],
) -> PrivateAssetService:
    """Compose PostgreSQL metadata and S3-compatible private object storage."""
    metadata = PostgresAssetMetadataRepository(connection_factory)
    objects = S3PrivateObjectStore(s3_client, private_bucket)
    audit = PostgresAuditRepository(connection_factory)\n    return PrivateAssetService(\n        profiles=profiles, objects=objects, metadata=metadata, audit_repository=audit\n    )
