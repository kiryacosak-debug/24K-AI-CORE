-- Tenant-scoped capability grants and one-use tool approval tokens.
BEGIN;

CREATE TABLE IF NOT EXISTS core_tool_scope_grants (
    grant_id UUID PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    subject TEXT NOT NULL,
    scope TEXT NOT NULL,
    granted_by TEXT NOT NULL,
    granted_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at TIMESTAMPTZ,
    revoked_at TIMESTAMPTZ,
    CHECK (length(tenant_id) BETWEEN 1 AND 256),
    CHECK (length(subject) BETWEEN 1 AND 256),
    CHECK (length(scope) BETWEEN 1 AND 128),
    CHECK (length(granted_by) BETWEEN 1 AND 256)
);

CREATE INDEX IF NOT EXISTS core_tool_scope_grants_lookup
    ON core_tool_scope_grants (tenant_id, subject, scope)
    WHERE revoked_at IS NULL;

ALTER TABLE core_tool_scope_grants ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_tool_scope_grants FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS core_tool_scope_grants_tenant_policy ON core_tool_scope_grants;
CREATE POLICY core_tool_scope_grants_tenant_policy ON core_tool_scope_grants
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));

CREATE TABLE IF NOT EXISTS core_tool_approval_tokens (
    token_sha256 CHAR(64) PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    subject TEXT NOT NULL,
    invocation_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    issued_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at TIMESTAMPTZ NOT NULL,
    consumed_at TIMESTAMPTZ,
    CHECK (token_sha256 ~ '^[0-9a-f]{64}$'),
    CHECK (length(tenant_id) BETWEEN 1 AND 256),
    CHECK (length(subject) BETWEEN 1 AND 256),
    CHECK (length(invocation_id) BETWEEN 1 AND 128),
    CHECK (length(tool_name) BETWEEN 1 AND 128),
    CHECK (expires_at > issued_at)
);

CREATE INDEX IF NOT EXISTS core_tool_approval_tokens_expiry
    ON core_tool_approval_tokens (expires_at)
    WHERE consumed_at IS NULL;

ALTER TABLE core_tool_approval_tokens ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_tool_approval_tokens FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS core_tool_approval_tokens_tenant_policy ON core_tool_approval_tokens;
CREATE POLICY core_tool_approval_tokens_tenant_policy ON core_tool_approval_tokens
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));

COMMIT;
