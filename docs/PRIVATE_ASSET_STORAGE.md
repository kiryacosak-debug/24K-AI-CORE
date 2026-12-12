# Private reference asset storage

The provider-neutral service is in `src/core24k/storage/private_assets.py`.

## Security behavior implemented

- Upload requires a verified `PrincipalContext` and an existing profile.
- Only the profile owner (or an explicitly authorized admin under the profile policy) can attach references.
- Accepted file signatures: PNG, JPEG, WebP. SVG/HTML and unknown formats are rejected.
- Upload size is capped at 20 MiB.
- The server determines media type from file bytes; it does not trust a browser-supplied MIME type or filename.
- SHA-256, byte size, media type, asset kind, owner and tenant are recorded.
- Object keys contain a one-way tenant namespace hash plus a random UUID; original filenames are not used.
- Downloads require metadata lookup under the authenticated tenant and use a signed URL capped at five minutes.
- Upload compensates by deleting the object if metadata persistence fails.

## Production adapters and composition

- `src/core24k/storage/postgres_metadata.py`: psycopg 3-compatible tenant-scoped metadata repository.
- `src/core24k/storage/s3_objects.py`: S3-compatible object store adapter for AWS S3 or MinIO.
- `src/core24k/storage/factory.py`: `build_private_asset_service(...)` composes those adapters with the profile repository.

Install the optional `postgres` and `s3` dependency extras. The backend must supply a trusted connection factory and configured S3 client. The bucket must block public access; the adapter never sets a public ACL and requests server-side AES256 encryption.

## Production image validation still required

The initial service checks file signatures, not complete image decoding. Before production, decode images in a resource-limited worker, enforce pixel/dimension limits, strip or normalize EXIF metadata as appropriate, scan uploads, and reject malformed or decompression-bomb files. The service does not yet generate thumbnails or run face/pose preprocessing.

## Deletion consistency

Deletion currently removes the object and then its metadata. A production adapter should use a transactional outbox/tombstone workflow so transient object-store failures cannot leave inconsistent metadata or inaccessible orphan objects.

## Important boundaries

The in-memory object store and metadata repository are test adapters only. They are not durable, encrypted, or suitable for deployment. No cloud bucket, PostgreSQL connection, credentials, or signed-URL provider is configured by these commits.
