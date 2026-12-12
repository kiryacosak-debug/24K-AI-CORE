# Signed outbox dispatch

The transactional outbox relay signs each published wake-up envelope with the
same HMAC-SHA256 contract verified by the worker dispatcher. The signature
covers message ID, tenant ID, event type, and aggregate ID. The message payload
remains sanitized metadata and is not trusted as a source of job parameters.

Both relay and dispatcher must receive the same deployment-provisioned secret
(at least 32 random bytes). Keep it outside source control and rotate it through
the deployment secret manager. A signature authenticates the envelope; it does
not make the broker or the in-memory deduplicator durable.
