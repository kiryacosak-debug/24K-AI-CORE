# PostgreSQL asset metadata adapter

Implementation: `src/core24k/storage/postgres_metadata.py`.

## Behavior

- Uses a psycopg 3-compatible connection factory without importing a driver globally.
- Opens a transaction for every operation.
- Installs the verified tenant with transaction-local `set_config('app.tenant_id', ..., true)`.
- Uses parameterized SQL for every value.
- Inserts, reads and deletes rows in `core_profile_assets`.
- Relies on PostgreSQL RLS and the composite same-tenant foreign key to enforce isolation.
- Returns the same `AssetMetadata` contract as the in-memory adapter.

## Wire-up

Create a connection factory in trusted backend configuration using a server-side database URL and the non-owner runtime role. Pass that factory to `PostgresAssetMetadataRepository`, then inject the repository into `PrivateAssetService`.

Do not create a connection factory from client-supplied configuration. The runtime role must not own tables, have `BYPASSRLS`, or be able to access migration credentials.

## Limitations

This is a repository adapter, not a provisioned database. No PostgreSQL server, credentials, connection pool, or production role is configured by the commit. The tests use a recording fake to verify SQL ordering and tenant context; they do not replace integration tests against a real PostgreSQL server with two independent tenants and a non-owner role.

The adapter expects a psycopg 3-compatible connection with `connection.transaction()` and `connection.cursor()`. Install the optional `postgres` dependency extra when wiring the real backend.


## S3-compatible private object storage

`src/core24k/storage/s3_objects.py` provides `S3PrivateObjectStore` for AWS S3 or a compatible service such as self-hosted MinIO. Install the optional `s3` extra and inject a configured boto3 client. The adapter:
- accepts only keys under `private/` and rejects path traversal;
- writes with server-side AES256 encryption and never sets a public ACL;
- deletes only objects under the private namespace;
- signs GET requests for at most 300 seconds.

The bucket/container itself must still have public access blocked and encryption policy enforced. No S3 bucket, MinIO server, credentials, or endpoint is provisioned by this repository change.
