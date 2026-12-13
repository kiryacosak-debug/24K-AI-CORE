"""Private, tenant-scoped reference asset storage."""

from core24k.storage.s3_objects import S3PrivateObjectStore
from core24k.storage.native_assets import SQLiteNativeAssetStore
from core24k.storage.private_assets import (
    AssetKind,
    AssetMetadata,
    AssetStorageError,
    InMemoryAssetMetadataRepository,
    InMemoryPrivateObjectStore,
    PrivateAssetService,
)

__all__ = [
    "AssetKind",
    "AssetMetadata",
    "AssetStorageError",
    "InMemoryAssetMetadataRepository",
    "InMemoryPrivateObjectStore",
    "PrivateAssetService",
    "S3PrivateObjectStore",
    "SQLiteNativeAssetStore",
]
