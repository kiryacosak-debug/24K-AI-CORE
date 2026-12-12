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

## Production adapter requirements

Implement `PrivateObjectStore` using a private bucket/container:
- Block public access at the bucket level.
- Encrypt at rest and in transit.
- Use random immutable object keys; never accept arbitrary client-supplied keys.
- Sign GET URLs only after the metadata service authorizes the caller; keep expiry short.
- Apply upload byte limits at the gateway as well as in this service.
- Do not log image bytes, signed URLs, access tokens, or sensitive prompt payloads.

Implement `AssetMetadataRepository` against PostgreSQL and use the same transaction-scoped verified tenant context described in `POSTGRES_RLS.md`. The existing `core_profile_assets` table is the metadata target. Enforce same-tenant profile foreign keys and tenant RLS in the database.

## Important boundaries

The in-memory object store and metadata repository are test adapters only. They are not durable, encrypted, or suitable for deployment. No cloud bucket, PostgreSQL connection, or signed-URL provider is configured by this commit.

The initial validation checks file signatures, not complete image decoding. Before production, decode images in a resource-limited worker, enforce pixel/dimension limits, strip or normalize EXIF metadata as appropriate, scan uploads, and reject malformed or decompression-bomb files. The service does not yet generate thumbnails or run face/pose preprocessing.

Deletion currently removes the object and then its metadata. A production adapter should use a transactional outbox/tombstone workflow so transient object-store failures cannot leave inconsistent metadata or inaccessible orphan objects.
