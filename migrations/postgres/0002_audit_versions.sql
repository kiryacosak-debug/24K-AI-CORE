-- Append-only audit log and immutable resource-version ledger.
-- Apply with a privileged migration role. Runtime role should receive INSERT/SELECT
-- only on audit tables (no UPDATE/DELETE); RLS remains a separate tenant boundary.
BEGIN;

CREATE TABLE IF NOT EXISTS core_audit_heads (
    tenant_id TEXT PRIMARY KEY,
    last_sequence BIGINT NOT NULL DEFAULT 0 CHECK (last_sequence >= 0),
    last_hash CHAR(64) NOT NULL
);

CREATE TABLE IF NOT EXISTS core_audit_events (
    event_id UUID PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    actor_subject TEXT NOT NULL,
    action TEXT NOT NULL,
    resource_type TEXT NOT NULL,
    resource_id TEXT NOT NULL,
    resource_version BIGINT NOT NULL CHECK (resource_version > 0),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL,
    sequence BIGINT NOT NULL CHECK (sequence > 0),
    previous_hash CHAR(64) NOT NULL,
    event_hash CHAR(64) NOT NULL,
    CONSTRAINT core_audit_events_tenant_sequence_unique UNIQUE (tenant_id, sequence),
    CONSTRAINT core_audit_events_resource_version_unique
        UNIQUE (tenant_id, resource_type, resource_id, resource_version)
);

CREATE INDEX IF NOT EXISTS core_audit_events_resource_idx
    ON core_audit_events (tenant_id, resource_type, resource_id, sequence);

CREATE TABLE IF NOT EXISTS core_resource_versions (
    tenant_id TEXT NOT NULL,
    resource_type TEXT NOT NULL,
    resource_id TEXT NOT NULL,
    version BIGINT NOT NULL CHECK (version > 0),
    event_id UUID NOT NULL,
    content_sha256 CHAR(64),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, resource_type, resource_id),
    CONSTRAINT core_resource_versions_event_fk
        FOREIGN KEY (event_id) REFERENCES core_audit_events(event_id)
        DEFERRABLE INITIALLY DEFERRED
);

CREATE OR REPLACE FUNCTION core_reject_audit_event_mutation()
RETURNS trigger
LANGUAGE plpgsql
AS $$
BEGIN
    RAISE EXCEPTION 'core_audit_events is append-only';
END;
$$;

DROP TRIGGER IF EXISTS core_audit_events_immutable ON core_audit_events;
CREATE TRIGGER core_audit_events_immutable
    BEFORE UPDATE OR DELETE ON core_audit_events
    FOR EACH ROW EXECUTE FUNCTION core_reject_audit_event_mutation();

ALTER TABLE core_audit_heads ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_audit_heads FORCE ROW LEVEL SECURITY;
ALTER TABLE core_audit_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_audit_events FORCE ROW LEVEL SECURITY;
ALTER TABLE core_resource_versions ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_resource_versions FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS core_audit_heads_tenant ON core_audit_heads;
CREATE POLICY core_audit_heads_tenant ON core_audit_heads
    FOR ALL
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));

DROP POLICY IF EXISTS core_audit_events_tenant ON core_audit_events;
CREATE POLICY core_audit_events_tenant ON core_audit_events
    FOR SELECT
    USING (tenant_id = current_setting('app.tenant_id', true));
DROP POLICY IF EXISTS core_audit_events_insert_tenant ON core_audit_events;
CREATE POLICY core_audit_events_insert_tenant ON core_audit_events
    FOR INSERT
    WITH CHECK (
        tenant_id = current_setting('app.tenant_id', true)
        AND actor_subject = current_setting('app.tenant_id', true)
    );

DROP POLICY IF EXISTS core_resource_versions_tenant ON core_resource_versions;
CREATE POLICY core_resource_versions_tenant ON core_resource_versions
    FOR ALL
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));

COMMIT;
