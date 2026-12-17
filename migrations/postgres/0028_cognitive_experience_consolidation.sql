-- Immutable tenant/context-scoped snapshots of verified experience patterns.
BEGIN;
CREATE TABLE IF NOT EXISTS core_experience_consolidation_snapshots (
    snapshot_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    context_ref TEXT NOT NULL,
    revision BIGINT NOT NULL CHECK (revision >= 1),
    state_json JSONB NOT NULL,
    content_sha256 CHAR(64) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, context_ref, revision)
);
CREATE INDEX IF NOT EXISTS core_experience_consolidation_scope_idx
    ON core_experience_consolidation_snapshots
       (tenant_id, context_ref, revision DESC);
ALTER TABLE core_experience_consolidation_snapshots ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_experience_consolidation_snapshots FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS core_experience_consolidation_tenant
    ON core_experience_consolidation_snapshots;
CREATE POLICY core_experience_consolidation_tenant
    ON core_experience_consolidation_snapshots
    FOR ALL
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));
CREATE OR REPLACE FUNCTION core_reject_experience_consolidation_mutation()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'experience consolidation snapshots are append-only'
        USING ERRCODE = '55000';
END;
$$;
DROP TRIGGER IF EXISTS core_experience_consolidation_immutable
    ON core_experience_consolidation_snapshots;
CREATE TRIGGER core_experience_consolidation_immutable
    BEFORE UPDATE OR DELETE ON core_experience_consolidation_snapshots
    FOR EACH ROW EXECUTE FUNCTION core_reject_experience_consolidation_mutation();
COMMIT;
