# Signed outbox dispatch

The transactional outbox relay signs each published wake-up envelope with the
same HMAC-SHA256 contract verified by the worker dispatcher. The signature
covers message ID, tenant ID, event type, and aggregate ID. The message payload
remains sanitized metadata and is not trusted as a source of job parameters.

Both relay and dispatcher must receive the same deployment-provisioned secret
(at least 32 random bytes). Keep it outside source control and rotate it through
the deployment secret manager. A signature authenticates the envelope; it does
not make the broker or the in-memory deduplicator durable.

## Resource outbox payload decoding

The generation resource dispatcher treats the persisted JSON payload as
untrusted input. It requires the exact resource-request field set and validates
string identifiers, exact integer and boolean types, finite submission time,
list element types and the parameters object before constructing a
`ResourceRequest`. It does not coerce strings, floats or truthy values into
resource limits or GPU requirements. Invalid payloads are routed through the
sanitized retry path rather than submitted to a scheduler.

The dispatcher also bounds batch and lease configuration and validates its
clock values. This is source hardening; it does not prove broker durability,
database grants, scheduler correctness or live dispatch acceptance.
