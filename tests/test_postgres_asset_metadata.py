from contextlib import contextmanager
import pytest

from core24k.auth.session import PrincipalContext, TenantScope
from core24k.profiles.access import ProfilePrincipal
from core24k.storage.private_assets import AssetKind, AssetMetadata
from core24k.storage.postgres_metadata import PostgresAssetMetadataRepository


def ctx(subject="acct-a"):
    return PrincipalContext(
        principal=ProfilePrincipal(subject),
        tenant=TenantScope(subject),
        issuer="issuer",
        audience="audience",
        expires_at=2_000_000_000,
    )


class FakeCursor:
    def __init__(self, connection):
        self.connection = connection
        self.row = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, query, params=()):
        self.connection.statements.append((" ".join(query.split()), params))
        normalized = " ".join(query.split()).upper()
        if normalized.startswith("SELECT SET_CONFIG"):
            assert params == (self.connection.expected_tenant,)
        if normalized.startswith("SELECT ASSET_ID"):
            self.row = self.connection.select_row
        if normalized.startswith("DELETE FROM"):
            self.row = self.connection.delete_row

    def fetchone(self):
        return self.row


class FakeConnection:
    def __init__(self, tenant, *, select_row=None, delete_row=None):
        self.expected_tenant = tenant
        self.select_row = select_row
        self.delete_row = delete_row
        self.statements = []
        self.transaction_count = 0

    @contextmanager
    def transaction(self):
        self.transaction_count += 1
        yield

    def cursor(self):
        return FakeCursor(self)


def factory_for(connection):
    @contextmanager
    def factory():
        yield connection
    return factory


def row(tenant="acct-a"):
    return (
        "a1b2c3d4-e5f6-4789-8abc-123456789012",
        tenant,
        "acct-a",
        "11111111-2222-4333-8444-555555555555",
        "private/tenant/assets/a1",
        "face_reference",
        "a" * 64,
        "image/png",
        1234,
    )


def metadata():
    return AssetMetadata(
        asset_id="a1b2c3d4-e5f6-4789-8abc-123456789012",
        tenant_id="acct-a",
        owner_subject="acct-a",
        profile_id="11111111-2222-4333-8444-555555555555",
        object_key="private/tenant/assets/a1",
        asset_kind=AssetKind.FACE_REFERENCE,
        content_sha256="a" * 64,
        media_type="image/png",
        byte_size=1234,
    )


def test_create_sets_transaction_local_tenant_before_insert():
    connection = FakeConnection("acct-a")
    repository = PostgresAssetMetadataRepository(factory_for(connection))
    repository.create(metadata(), ctx())
    assert connection.transaction_count == 1
    assert connection.statements[0][0].startswith("SELECT set_config")
    assert "INSERT INTO core_profile_assets" in connection.statements[1][0]


def test_create_rejects_cross_tenant_metadata_before_database_access():
    connection = FakeConnection("acct-a")
    repository = PostgresAssetMetadataRepository(factory_for(connection))
    bad = AssetMetadata(**{**metadata().__dict__, "tenant_id": "acct-b"})
    with pytest.raises(PermissionError):
        repository.create(bad, ctx())
    assert connection.statements == []


def test_get_returns_metadata_inside_verified_tenant_transaction():
    connection = FakeConnection("acct-a", select_row=row())
    repository = PostgresAssetMetadataRepository(factory_for(connection))
    result = repository.get(metadata().asset_id, ctx())
    assert result == metadata()
    assert connection.statements[0][0].startswith("SELECT set_config")
    assert "WHERE asset_id = %s" in connection.statements[1][0]
    assert "owner_subject" in connection.statements[1][0]
    assert connection.statements[1][1] == (metadata().asset_id,)


def test_get_hides_missing_or_rls_filtered_rows():
    connection = FakeConnection("acct-a", select_row=None)
    repository = PostgresAssetMetadataRepository(factory_for(connection))
    with pytest.raises(KeyError):
        repository.get(metadata().asset_id, ctx())


def test_delete_returns_deleted_metadata_and_is_tenant_scoped():
    connection = FakeConnection("acct-a", delete_row=row())
    repository = PostgresAssetMetadataRepository(factory_for(connection))
    result = repository.delete(metadata().asset_id, ctx())
    assert result == metadata()
    assert "DELETE FROM core_profile_assets" in connection.statements[1][0]
    assert "owner_subject" in connection.statements[1][0]
    assert connection.statements[1][1] == (metadata().asset_id,)


def test_delete_hides_rows_filtered_by_rls():
    connection = FakeConnection("acct-a", delete_row=None)
    repository = PostgresAssetMetadataRepository(factory_for(connection))
    with pytest.raises(KeyError):
        repository.delete(metadata().asset_id, ctx())


def test_queries_are_parameterized_and_tenant_context_is_transaction_local():
    connection = FakeConnection("acct-a", select_row=row())
    repository = PostgresAssetMetadataRepository(factory_for(connection))
    repository.get(metadata().asset_id, ctx())
    assert "acct-a" not in connection.statements[0][0]
    assert connection.statements[0][1] == ("acct-a",)
    assert connection.statements[1][1] == ("acct-a", metadata().asset_id)
