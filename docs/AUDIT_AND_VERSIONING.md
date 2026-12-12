# Private reference asset storage

The provider-neutral service is in `src/core24k/storage/private_assets.py`.

## Security behavior implemented

- Upload requires a verified `PrincipalContext` and an existing profile.
- Only the profile owner (or an explicitly authorized admin under the profile policy) can attach references.
- Accepted image formats are decoded PNG, JPEG, and WebP. Matching a file signature alone is no longer sufficient.
- Upload size is capped at 20 MiB.
- Pillow fully decodes the image; malformed, truncated, animated, oversized-dimension and excessive-pixel inputs are rejected.
- EXIF orientation is applied, then the image is re-encoded from pixel data into its original supported format. EXIF, camera identifiers, embedded thumbnails, comments and other source metadata are not copied.
- SHA-256, normalized byte size, media type, asset kind, owner and tenant are recorded.
- Object keys contain a one-way tenant namespace hash plus a random UUID; original filenames are not used.
- Downloads require metadata lookup under the authenticated tenant and use a signed URL capped at five minutes.
- Upload compensates by deleting the object if metadata persistence fails.

## Image resource limits

Default sanitizer limits are 20 MiB compressed bytes, 10,000 pixels per dimension and 40 million total pixels. These are server-side defaults and can be tightened by deployment policy. Pillow decompression-bomb warnings are treated as errors. Animated references are rejected to keep the reference path deterministic; video ingestion belongs in a separate pipeline.

Install the optional `images` extra (or `dev` for tests) to provide Pillow.

## Production adapters and composition

- `src/core24k/storage/postgres_metadata.py`: psycopg 3-compatible tenant-scoped metadata repository.
- `src/core24k/storage/s3_objects.py`: S3-compatible object store adapter for AWS S3 or MinIO.
- `src/core24k/storage/factory.py`: `build_private_asset_service(...)` composes those adapters with the profile repository.

Install the optional `postgres` and `s3` dependency extras. The backend must supply a trusted connection factory and configured S3 client. The bucket must block public access; the adapter never sets a public ACL and requests server-side AES256 encryption.

## Still required before production

Run image decoding in a resource-limited worker/container with memory, CPU and wall-clock limits. Consider malware scanning and content policy checks before making references available to inference workers. The current service does not yet generate thumbnails or run face/pose preprocessing.

## Deletion consistency

Deletion currently removes the object and then its metadata. A production adapter should use a transactional outbox/tombstone workflow so transient object-store failures cannot leave inconsistent metadata or inaccessible orphan objects.

## Important boundaries

The in-memory object store and metadata repository are test adapters only. They are not durable, encrypted, or suitable for deployment. No cloud bucket, PostgreSQL connection, credentials, or signed-URL provider is configured by these commits.


## Audit log and resource versions

The audit subsystem is in `src/core24k/audit/`:
- append-only event drafts with an explicit metadata allow-list;
- per-tenant, sequence-ordered SHA-256 hash chain;
- per-resource monotonically increasing version numbers;
- event history and chain-integrity verification;
- PostgreSQL adapter serializes appends with row locks and uses transaction-local tenant RLS context.

The audit payload intentionally excludes prompts, image bytes, signed URLs, credentials and biometric embeddings. Store only operational metadata and content hashes. PostgreSQL runtime grants must permit SELECT/INSERT on events, SELECT/INSERT/UPDATE on chain heads and resource-version rows, and must deny UPDATE/DELETE on the event table. The migration enables RLS but does not create database roles or grant privileges.

The in-memory audit adapter is for tests only. The PostgreSQL migration has not yet been applied to a live database or tested against concurrent production traffic. Hash chaining detects edits to retained rows; it does not prevent a privileged database administrator from rewriting the entire chain. For stronger tamper evidence, periodically anchor the latest tenant chain hash in an independently controlled immutable store.
