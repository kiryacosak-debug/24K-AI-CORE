-- Tenant-scoped immutable audit events for native tool invocation.
BEGIN;
CREATE TABLE IF NOT EXISTS core_tool_audit_events (
    tenant_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    invocation_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    tool_version TEXT NOT NULL,
    risk TEXT NOT NULL CHECK (risk IN ('read_only','mutating','external')),
    phase TEXT NOT NULL CHECK (phase IN ('started','denied','succeeded','failed')),
    occurred_at TIMESTAMPTZ NOT NULL,
    arguments_sha256 CHAR(64) NOT NULL CHECK (arguments_sha256 ~ '^[0-9a-f]{64}$'),
    result_sha256 CHAR(64) CHECK (result_sha256 IS NULL OR result_sha256 ~ '^[0-9a-f]{64}$'),
    reason_code TEXT CHECK (reason_code IS NULL OR reason_code ~ '^[a-z0-9_.-]{1,64}$'),
    PRIMARY KEY (tenant_id, event_id)
);
CREATE INDEX IF NOT EXISTS idx_core_tool_audit_invocation
    ON core_tool_audit_events (tenant_id, invocation_id, occurred_at);
CREATE INDEX IF NOT EXISTS idx_core_tool_audit_recent
    ON core_tool_audit_events (tenant_id, occurred_at DESC);
CREATE OR REPLACE FUNCTION core_reject_tool_audit_mutation()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'core_tool_audit_events is append-only';
END;
$$;
DROP TRIGGER IF EXISTS core_tool_audit_events_immutable ON core_tool_audit_events;
CREATE TRIGGER core_tool_audit_events_immutable
    BEFORE UPDATE OR DELETE ON core_tool_audit_events
    FOR EACH ROW EXECUTE FUNCTION core_reject_tool_audit_mutation();
ALTER TABLE core_tool_audit_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_tool_audit_events FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS core_tool_audit_events_tenant_select ON core_tool_audit_events;
CREATE POLICY core_tool_audit_events_tenant_select ON core_tool_audit_events
    FOR SELECT USING (tenant_id = current_setting('app.tenant_id', true));
DROP POLICY IF EXISTS core_tool_audit_events_tenant_insert ON core_tool_audit_events;
CREATE POLICY core_tool_audit_events_tenant_insert ON core_tool_audit_events
    FOR INSERT WITH CHECK (tenant_id = current_setting('app.tenant_id', true));
COMMIT;
