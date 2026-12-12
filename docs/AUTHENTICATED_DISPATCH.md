# Authenticated worker dispatch

The broker consumer treats messages as wake-up signals, not trusted job payloads.
Before tenant context is created or a message ID is recorded for deduplication,
the consumer verifies an HMAC-SHA256 signature over the ordered envelope fields:
message ID, tenant ID, event type, and aggregate ID.

`HMACDispatchMessageVerifier` uses only the Python standard library. The
signing secret must contain at least 32 random bytes and must be provisioned
outside the repository (for example through the worker deployment's secret
manager). Producers must sign the exact same four fields; changing any field
invalidates the signature. Never log the secret or include it in job payloads.

`InMemoryMessageDeduplicator` remains a test adapter only. Production still
requires a durable atomic deduplication store. The tenant-context resolver must
also derive a principal only after the signed envelope has passed verification.
