# 24K AI CORE deployment templates

These are infrastructure templates, not deployed resources. They contain no
credentials and do not select an identity provider, database host, GPU vendor,
or model artifact.

## Private AWS S3 asset bucket

`aws/private-assets` creates a private bucket with:
- all four S3 Block Public Access controls enabled;
- bucket-owner-enforced object ownership;
- versioning enabled;
- server-side encryption at rest;
- a bucket policy denying non-TLS requests;
- deletion protection enabled by default.

Use the output `private_asset_bucket` as `CORE_PRIVATE_ASSET_BUCKET`.
The application obtains AWS credentials through the normal AWS SDK credential
chain; do not put access keys in Terraform variables or the repository.
The runtime IAM identity still needs narrowly scoped bucket/object permissions
for the configured bucket. The template intentionally does not create IAM
users or long-lived access keys.

Example operator workflow:

```bash
cd deploy/aws/private-assets
terraform init
terraform plan -var='aws_region=eu-central-1' -var='bucket_name=YOUR-UNIQUE-PRIVATE-BUCKET'
terraform apply -var='aws_region=eu-central-1' -var='bucket_name=YOUR-UNIQUE-PRIVATE-BUCKET'
```

Review the plan and configure the cloud identity/role before applying. This
repository has not run Terraform or created any cloud resource.


## PostgreSQL role bootstrap

After the database exists, a PostgreSQL administrator runs
`postgres/bootstrap_roles.sql` once to create separate `core_migrator`,
`core_runtime`, `core_outbox_relay` and `core_scheduler` roles without
embedding passwords. Set each role's password through the secret manager or
interactive `psql \\password role_name` before using its DSN. Run the migration
CLI with `CORE_DATABASE_URL` pointing to `core_migrator`, then rerun the role
bootstrap after migrations so runtime grants include the newly created tables.
 It grants runtime DML
only on public tables that have both RLS enabled and forced, excludes the
migration ledger, and limits the BYPASSRLS relay to SELECT/UPDATE on
`generation_resource_outbox`. The scheduler owns its isolated
`core_scheduler` schema.

Run the bootstrap again after adding migrations so newly created tables are
considered only after their RLS policies are installed. Review the grants against the exact enabled modules
before production use. This script has not been executed against a database.
