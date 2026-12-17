-- Tenant-scoped immutable canonical identity reference metadata.
BEGIN;
CREATE TABLE IF NOT EXISTS core_identity_references (
    tenant_id TEXT NOT NULL,
    reference_id TEXT NOT NULL,
    character_id TEXT NOT NULL,
    asset_uri TEXT NOT NULL,
    view_angle TEXT NOT NULL CHECK (view_angle IN (
        'front', 'left_profile', 'right_profile',
        'left_three_quarter', 'right_three_quarter', 'unknown'
    )),
    quality_score DOUBLE PRECISION CHECK (
        quality_score IS NULL OR (quality_score >= 0 AND quality_score <= 1)
    ),
    canonical_version BIGINT NOT NULL CHECK (canonical_version >= 1),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, reference_id)
);
CREATE INDEX IF NOT EXISTS core_identity_references_character_idx
    ON core_identity_references (tenant_id, character_id, reference_id);
ALTER TABLE core_identity_references ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_identity_references FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS core_identity_references_tenant ON core_identity_references;
CREATE POLICY core_identity_references_tenant
    ON core_identity_references
    FOR ALL
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));
CREATE OR REPLACE FUNCTION core_reject_identity_reference_mutation()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'canonical identity references are immutable'
        USING ERRCODE = '55000';
END;
$$;
DROP TRIGGER IF EXISTS core_identity_reference_immutable
    ON core_identity_references;
CREATE TRIGGER core_identity_reference_immutable
    BEFORE UPDATE OR DELETE ON core_identity_references
    FOR EACH ROW EXECUTE FUNCTION core_reject_identity_reference_mutation();
COMMIT;
