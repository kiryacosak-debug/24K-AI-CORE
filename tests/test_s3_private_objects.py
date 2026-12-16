import pytest

from core24k.storage.private_assets import AssetStorageError
from core24k.storage.s3_objects import S3PrivateObjectStore


class FakeS3:
    def __init__(self):
        self.calls = []

    def put_object(self, **kwargs):
        self.calls.append(("put_object", kwargs))

    def delete_object(self, **kwargs):
        self.calls.append(("delete_object", kwargs))

    def generate_presigned_url(self, operation, *, Params, ExpiresIn):
        self.calls.append(("presign", operation, Params, ExpiresIn))
        return "https://private.example/signed"


def test_put_uses_private_namespace_and_server_side_encryption_without_public_acl():
    client = FakeS3()
    store = S3PrivateObjectStore(client, "24k-private")
    store.put_private("private/tenant/assets/id", b"image", "image/png")
    name, args = client.calls[0]
    assert name == "put_object"
    assert args["ServerSideEncryption"] == "AES256"
    assert "ACL" not in args
    assert args["Bucket"] == "24k-private"


def test_rejects_non_private_or_traversal_keys():
    store = S3PrivateObjectStore(FakeS3(), "24k-private")
    for key in ("public/file.png", "private/../secret", "private/a/../../secret"):
        with pytest.raises(AssetStorageError):
            store.delete(key)


def test_presigned_url_is_short_lived_and_scoped_to_private_key():
    client = FakeS3()
    store = S3PrivateObjectStore(client, "24k-private")
    url = store.presign_get("private/tenant/assets/id", 90)
    assert url.startswith("https://")
    assert client.calls[0][1] == "get_object"
    assert client.calls[0][3] == 90


def test_presigned_url_lifetime_is_bounded():
    store = S3PrivateObjectStore(FakeS3(), "24k-private")
    with pytest.raises(ValueError):
        store.presign_get("private/tenant/assets/id", 301)
