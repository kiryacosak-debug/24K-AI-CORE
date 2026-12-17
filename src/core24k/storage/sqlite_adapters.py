"""Durable, dependency-free SQLite adapters for local/private CORE storage.

This adapter keeps profile metadata, reference metadata and private image bytes
in one SQLite database. It is suitable for a single-host deployment; multi-host
production should use PostgreSQL + private object storage.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.profiles.access import (
    ProfileAccessError, ProfileRecord, ProfileVisibility,
    can_delete_profile, can_read_profile, can_update_profile,
)
from core24k.profiles.store import ProfileRepository
from core24k.storage.private_assets import (
    AssetKind, AssetMetadata, AssetStorageError, AssetMetadataRepository,
    PrivateObjectStore,
)


class SQLitePrivateStorage:
    """SQLite-backed profile, metadata and private object adapters."""

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = str(Path(database_path).expanduser())
        if self.database_path == ":memory:":
            raise ValueError("durable private storage requires a file-backed SQLite database")
        Path(self.database_path).resolve().parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.execute("PRAGMA busy_timeout=30000")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def _initialize(self) -> None:
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS core_profiles (
                    profile_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    owner_id TEXT NOT NULL,
                    visibility TEXT NOT NULL CHECK(visibility IN ('private','public')),
                    display_name TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS core_profiles_tenant_idx
                    ON core_profiles(tenant_id, owner_id);
                CREATE TABLE IF NOT EXISTS core_private_assets (
                    asset_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    owner_subject TEXT NOT NULL,
                    profile_id TEXT NOT NULL,
                    object_key TEXT NOT NULL UNIQUE,
                    asset_kind TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    media_type TEXT NOT NULL,
                    byte_size INTEGER NOT NULL CHECK(byte_size > 0),
                    FOREIGN KEY(profile_id) REFERENCES core_profiles(profile_id)
                );
                CREATE INDEX IF NOT EXISTS core_assets_tenant_idx
                    ON core_private_assets(tenant_id, owner_subject, asset_id);
                CREATE TABLE IF NOT EXISTS core_private_objects (
                    object_key TEXT PRIMARY KEY,
                    media_type TEXT NOT NULL,
                    content BLOB NOT NULL
                );
            """)

    @staticmethod
    def _profile(row: tuple[Any, ...]) -> ProfileRecord:
        return ProfileRecord(
            profile_id=str(row[0]), owner_id=str(row[1]),
            visibility=ProfileVisibility(str(row[2])), display_name=str(row[3]),
        )

    def list_for(self, context: PrincipalContext) -> tuple[ProfileRecord, ...]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT profile_id,owner_id,visibility,display_name FROM core_profiles "
                "WHERE tenant_id=? ORDER BY display_name,profile_id",
                (context.tenant.tenant_id,),
            ).fetchall()
        return tuple(self._profile(row) for row in rows if can_read_profile(self._profile(row), context.principal))

    def _get_profile(self, profile_id: str, context: PrincipalContext) -> ProfileRecord:
        with self._connect() as db:
            row = db.execute(
                "SELECT profile_id,owner_id,visibility,display_name FROM core_profiles "
                "WHERE profile_id=? AND tenant_id=?",
                (profile_id, context.tenant.tenant_id),
            ).fetchone()
        if row is None:
            raise KeyError(profile_id)
        profile = self._profile(row)
        require_same_tenant(context.tenant.tenant_id, context)
        if not can_read_profile(profile, context.principal):
            raise ProfileAccessError("profile is private or unavailable")
        return profile

    def _create_profile(self, profile: ProfileRecord, context: PrincipalContext) -> ProfileRecord:
        if profile.is_system_template or profile.owner_id != context.principal.user_id:
            raise ProfileAccessError("private profile owner must match authenticated account")
        require_same_tenant(context.tenant.tenant_id, context)
        with self._connect() as db:
            db.execute(
                "INSERT INTO core_profiles(profile_id,tenant_id,owner_id,visibility,display_name) "
                "VALUES(?,?,?,?,?)",
                (profile.profile_id, context.tenant.tenant_id, profile.owner_id,
                 profile.visibility.value, profile.display_name),
            )
        return profile

    def update(self, profile: ProfileRecord, context: PrincipalContext) -> ProfileRecord:
        current = self._get_profile(profile.profile_id, context)
        if not can_update_profile(current, context.principal) or profile.owner_id != current.owner_id:
            raise ProfileAccessError("profile cannot be modified by this account")
        if profile.is_system_template:
            raise ProfileAccessError("system templates are immutable")
        with self._connect() as db:
            result = db.execute(
                "UPDATE core_profiles SET visibility=?,display_name=? "
                "WHERE profile_id=? AND tenant_id=? AND owner_id=?",
                (profile.visibility.value, profile.display_name, profile.profile_id,
                 context.tenant.tenant_id, context.principal.user_id),
            )
            if result.rowcount != 1:
                raise KeyError(profile.profile_id)
        return profile

    def delete(self, profile_id: str, context: PrincipalContext) -> None:
        profile = self._get_profile(profile_id, context)
        if not can_delete_profile(profile, context.principal):
            raise ProfileAccessError("profile cannot be deleted")
        with self._connect() as db:
            count = db.execute(
                "SELECT COUNT(*) FROM core_private_assets WHERE profile_id=? AND tenant_id=?",
                (profile_id, context.tenant.tenant_id),
            ).fetchone()[0]
            if count:
                raise ProfileAccessError("delete profile assets before deleting this profile")
            result = db.execute(
                "DELETE FROM core_profiles WHERE profile_id=? AND tenant_id=? AND owner_id=?",
                (profile_id, context.tenant.tenant_id, context.principal.user_id),
            )
            if result.rowcount != 1:
                raise KeyError(profile_id)

    def _put_private(self, object_key: str, content: bytes, media_type: str) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT INTO core_private_objects(object_key,media_type,content) VALUES(?,?,?)",
                (object_key, media_type, sqlite3.Binary(content)),
            )

    def _get_private(self, object_key: str) -> bytes:
        with self._connect() as db:
            row = db.execute(
                "SELECT content FROM core_private_objects WHERE object_key=?", (object_key,)
            ).fetchone()
        if row is None:
            raise KeyError(object_key)
        return bytes(row[0])

    def _delete_object(self, object_key: str) -> None:
        with self._connect() as db:
            db.execute("DELETE FROM core_private_objects WHERE object_key=?", (object_key,))

    def presign_get(self, object_key: str, expires_in_seconds: int) -> str:
        raise NotImplementedError("SQLite storage streams assets through the authenticated gateway")

    @staticmethod
    def _metadata(row: tuple[Any, ...]) -> AssetMetadata:
        return AssetMetadata(
            asset_id=str(row[0]), tenant_id=str(row[1]), owner_subject=str(row[2]),
            profile_id=str(row[3]), object_key=str(row[4]), asset_kind=AssetKind(str(row[5])),
            content_sha256=str(row[6]), media_type=str(row[7]), byte_size=int(row[8]),
        )

    def _create_asset_metadata(self, metadata: AssetMetadata, context: PrincipalContext) -> None:
        require_same_tenant(metadata.tenant_id, context)
        if metadata.owner_subject != context.principal.user_id:
            raise AssetStorageError("asset owner does not match authenticated account")
        with self._connect() as db:
            db.execute(
                "INSERT INTO core_private_assets(asset_id,tenant_id,owner_subject,profile_id,"
                "object_key,asset_kind,content_sha256,media_type,byte_size) VALUES(?,?,?,?,?,?,?,?,?)",
                (metadata.asset_id, metadata.tenant_id, metadata.owner_subject,
                 metadata.profile_id, metadata.object_key, metadata.asset_kind.value,
                 metadata.content_sha256, metadata.media_type, metadata.byte_size),
            )

    def _get_asset_metadata(self, asset_id: str, context: PrincipalContext) -> AssetMetadata:
        with self._connect() as db:
            row = db.execute(
                "SELECT asset_id,tenant_id,owner_subject,profile_id,object_key,asset_kind,"
                "content_sha256,media_type,byte_size FROM core_private_assets "
                "WHERE asset_id=? AND tenant_id=? AND owner_subject=?",
                (asset_id, context.tenant.tenant_id, context.principal.user_id),
            ).fetchone()
        if row is None:
            raise AssetStorageError("asset is private or unavailable")
        return self._metadata(row)

    def _list_asset_metadata(self, context: PrincipalContext, *, limit: int) -> tuple[AssetMetadata, ...]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT asset_id,tenant_id,owner_subject,profile_id,object_key,asset_kind,content_sha256,media_type,byte_size FROM core_private_assets WHERE tenant_id=? AND owner_subject=? ORDER BY rowid DESC LIMIT ?",
                (context.tenant.tenant_id, context.principal.user_id, limit),
            ).fetchall()
        return tuple(self._metadata(row) for row in rows)

    def _delete_asset_metadata(self, asset_id: str, context: PrincipalContext) -> AssetMetadata:
        metadata = self._get_asset_metadata(asset_id, context)
        with self._connect() as db:
            db.execute(
                "DELETE FROM core_private_assets WHERE asset_id=? AND tenant_id=? AND owner_subject=?",
                (asset_id, context.tenant.tenant_id, context.principal.user_id),
            )
        return metadata

 
class SQLiteProfileRepository:
    def __init__(self, storage: SQLitePrivateStorage) -> None:
        self.storage = storage

    def list_for(self, context: PrincipalContext) -> tuple[ProfileRecord, ...]:
        return self.storage.list_for(context)

    def get(self, profile_id: str, context: PrincipalContext) -> ProfileRecord:
        return self.storage._get_profile(profile_id, context)

    def create(self, profile: ProfileRecord, context: PrincipalContext) -> ProfileRecord:
        return self.storage._create_profile(profile, context)

    def update(self, profile: ProfileRecord, context: PrincipalContext) -> ProfileRecord:
        return self.storage.update(profile, context)

    def delete(self, profile_id: str, context: PrincipalContext) -> None:
        self.storage.delete(profile_id, context)


class SQLitePrivateObjectStore:
    def __init__(self, storage: SQLitePrivateStorage) -> None:
        self.storage = storage

    def put_private(self, object_key: str, content: bytes, media_type: str) -> None:
        self.storage._put_private(object_key, content, media_type)

    def get_private(self, object_key: str) -> bytes:
        return self.storage._get_private(object_key)

    def delete(self, object_key: str) -> None:
        self.storage._delete_object(object_key)

    def presign_get(self, object_key: str, expires_in_seconds: int) -> str:
        return self.storage.presign_get(object_key, expires_in_seconds)


class SQLiteAssetMetadataRepository:
    def __init__(self, storage: SQLitePrivateStorage) -> None:
        self.storage = storage

    def create(self, metadata: AssetMetadata, context: PrincipalContext) -> None:
        self.storage._create_asset_metadata(metadata, context)

    def get(self, asset_id: str, context: PrincipalContext) -> AssetMetadata:
        return self.storage._get_asset_metadata(asset_id, context)

    def delete(self, asset_id: str, context: PrincipalContext) -> AssetMetadata:
        return self.storage._delete_asset_metadata(asset_id, context)

    def list_for(self, context: PrincipalContext, *, limit: int) -> tuple[AssetMetadata, ...]:
        return self.storage._list_asset_metadata(context, limit=limit)
