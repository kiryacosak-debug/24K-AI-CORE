from contextlib import contextmanager

from core24k.profiles.store import InMemoryProfileRepository
from core24k.storage.factory import build_private_asset_service
from core24k.storage.postgres_metadata import PostgresAssetMetadataRepository
from core24k.storage.private_assets import PrivateAssetService
from core24k.storage.s3_objects import S3PrivateObjectStore


class FakeS3:
    pass


class FakeConnection:
    pass


def test_factory_composes_production_adapters_without_creating_external_resources():
    connection = FakeConnection()

    @contextmanager
    def connection_factory():
        yield connection

    service = build_private_asset_service(
        profiles=InMemoryProfileRepository(),
        s3_client=FakeS3(),
        private_bucket="24k-private",
        connection_factory=connection_factory,
    )

    assert isinstance(service, PrivateAssetService)
    assert isinstance(service._metadata, PostgresAssetMetadataRepository)
    assert isinstance(service._objects, S3PrivateObjectStore)
