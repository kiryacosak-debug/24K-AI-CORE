-- Tenant-scoped durable semantic graph snapshots for the cognitive core.
BEGIN;
CREATE TABLE IF NOT EXISTS core_semantic_memory_snapshots (
    tenant_id TEXT NOT NULL,
    context_ref TEXT NOT NULL,
    state_json JSONB NOT NULL,
    revision BIGINT NOT NULL DEFAULT 1 CHECK (revision >= 1),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, context_ref)
);
CREATE INDEX IF NOT EXISTS core_semantic_memory_snapshots_updated_idx
    ON core_semantic_memory_snapshots (tenant_id, updated_at DESC);
ALTER TABLE core_semantic_memory_snapshots ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_semantic_memory_snapshots FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS core_semantic_memory_snapshots_tenant ON core_semantic_memory_snapshots;
CREATE POLICY core_semantic_memory_snapshots_tenant
    ON core_semantic_memory_snapshots
    FOR ALL
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));
COMMIT;
