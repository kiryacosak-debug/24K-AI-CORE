"""S3-compatible private object-store adapter (AWS S3 or self-hosted MinIO).

The bucket must be configured private at provider level. This adapter never
sets a public ACL and requests server-side encryption on object writes.
"""
from __future__ import annotations

from typing import Any

from core24k.storage.private_assets import AssetStorageError


class S3PrivateObjectStore:
    """Thin adapter over a configured boto3 S3 client."""

    def __init__(self, client: Any, bucket: str) -> None:
        if not bucket or not bucket.strip():
            raise ValueError("private object bucket name is required")
        self._client = client
        self._bucket = bucket

    def put_private(self, object_key: str, content: bytes, media_type: str) -> None:
        if not object_key.startswith("private/") or ".." in object_key.split("/"):
            raise AssetStorageError("object key is outside the private namespace")
        self._client.put_object(
            Bucket=self._bucket,
            Key=object_key,
            Body=content,
            ContentType=media_type,
            ServerSideEncryption="AES256",
        )

    def get_private(self, object_key: str) -> bytes:
        if not object_key.startswith("private/") or ".." in object_key.split("/"):
            raise AssetStorageError("object key is outside the private namespace")
        try:
            response = self._client.get_object(Bucket=self._bucket, Key=object_key)
            body = response["Body"]
            content = body.read()
            body.close()
            if not isinstance(content, bytes):
                raise TypeError("object body did not return bytes")
            return content
        except Exception as exc:
            raise AssetStorageError("could not read private object") from exc

    def delete(self, object_key: str) -> None:
        if not object_key.startswith("private/") or ".." in object_key.split("/"):
            raise AssetStorageError("object key is outside the private namespace")
        self._client.delete_object(Bucket=self._bucket, Key=object_key)

    def presign_get(self, object_key: str, expires_in_seconds: int) -> str:
        if not object_key.startswith("private/") or ".." in object_key.split("/"):
            raise AssetStorageError("object key is outside the private namespace")
        if not 1 <= expires_in_seconds <= 300:
            raise ValueError("signed URL lifetime must be between 1 and 300 seconds")
        try:
            return str(
                self._client.generate_presigned_url(
                    "get_object",
                    Params={"Bucket": self._bucket, "Key": object_key},
                    ExpiresIn=expires_in_seconds,
                )
            )
        except Exception as exc:
            raise AssetStorageError("could not authorize private object download") from exc
