"""PostgreSQL-backed asset metadata repository.

Uses a psycopg 3-compatible connection factory but imports no driver at module
import time. Each operation starts a transaction and installs the verified
tenant into transaction-local PostgreSQL RLS context before issuing SQL.
"""
from __future__ import annotations

from typing import Any, Callable, ContextManager

from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.storage.private_assets import AssetKind, AssetMetadata, AssetStorageError


ConnectionFactory = Callable[[], ContextManager[Any]]


class PostgresAssetMetadataRepository:
    """Durable metadata adapter; pass a trusted psycopg connection factory."""

    def __init__(self, connection_factory: ConnectionFactory) -> None:
        self._connection_factory = connection_factory

    @staticmethod
    def _install_tenant(cursor: Any, context: PrincipalContext) -> None:
        # SET LOCAL semantics: value is cleared automatically at transaction end.
        cursor.execute(
            "SELECT set_config('app.tenant_id', %s, true)",
            (context.tenant.tenant_id,),
        )

    @staticmethod
    def _to_metadata(row: tuple[Any, ...]) -> AssetMetadata:
        return AssetMetadata(
            asset_id=str(row[0]),
            tenant_id=str(row[1]),
            owner_subject=str(row[2]),
            profile_id=str(row[3]),
            object_key=str(row[4]),
            asset_kind=AssetKind(str(row[5])),
            content_sha256=str(row[6]).strip(),
            media_type=str(row[7]),
            byte_size=int(row[8]),
        )

    def create(self, metadata: AssetMetadata, context: PrincipalContext) -> None:
        require_same_tenant(metadata.tenant_id, context)
        if metadata.owner_subject != context.principal.user_id:
            raise AssetStorageError("asset owner does not match authenticated account")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        """
                        INSERT INTO core_profile_assets (
                            asset_id, tenant_id, owner_subject, profile_id, object_key, asset_kind,
                            content_sha256, media_type, byte_size
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            metadata.asset_id,
                            metadata.tenant_id,
                            metadata.owner_subject,
                            metadata.profile_id,
                            metadata.object_key,
                            metadata.asset_kind.value,
                            metadata.content_sha256,
                            metadata.media_type,
                            metadata.byte_size,
                        ),
                    )

    def get(self, asset_id: str, context: PrincipalContext) -> AssetMetadata:
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        """
                        SELECT asset_id, tenant_id, owner_subject, profile_id, object_key,
                               asset_kind, content_sha256, media_type, byte_size
                        FROM core_profile_assets
                        WHERE asset_id = %s
                        """,
                        (asset_id,),
                    )
                    row = cursor.fetchone()
                    if row is None:
                        raise KeyError(asset_id)
                    metadata = self._to_metadata(row)
                    try:
                        require_same_tenant(metadata.tenant_id, context)
                    except PermissionError as exc:
                        raise AssetStorageError("asset is private or unavailable") from exc
                    if metadata.owner_subject != context.principal.user_id:
                        raise AssetStorageError("asset is private or unavailable")
                    return metadata

    def list_for(self, context: PrincipalContext, *, limit: int) -> tuple[AssetMetadata, ...]:
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute("SELECT asset_id,tenant_id,owner_subject,profile_id,object_key,asset_kind,content_sha256,media_type,byte_size FROM core_profile_assets WHERE tenant_id=%s AND owner_subject=%s ORDER BY created_at DESC, asset_id DESC LIMIT %s", (context.tenant.tenant_id, context.principal.user_id, limit))
                    return tuple(self._to_metadata(row) for row in cursor.fetchall())

    def delete(self, asset_id: str, context: PrincipalContext) -> AssetMetadata:
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        """
                        DELETE FROM core_profile_assets
                        WHERE asset_id = %s
                        RETURNING asset_id, tenant_id, owner_subject, profile_id, object_key,
                                  asset_kind, content_sha256, media_type, byte_size
                        """,
                        (asset_id,),
                    )
                    row = cursor.fetchone()
                    if row is None:
                        raise KeyError(asset_id)
                    metadata = self._to_metadata(row)
                    require_same_tenant(metadata.tenant_id, context)
                    return metadata
