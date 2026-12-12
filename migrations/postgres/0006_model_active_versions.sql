-- Durable tenant-scoped active-version pointers.
-- Candidate artifacts remain subject to the verified registry before promotion.
BEGIN;

CREATE TABLE IF NOT EXISTS core_model_active_versions (
    tenant_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    active_version TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, model_id),
    CONSTRAINT core_model_active_versions_model_id_nonempty
        CHECK (length(btrim(model_id)) > 0),
    CONSTRAINT core_model_active_versions_version_nonempty
        CHECK (length(btrim(active_version)) > 0)
);

ALTER TABLE core_model_active_versions ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_model_active_versions FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS core_model_active_versions_tenant
    ON core_model_active_versions;
CREATE POLICY core_model_active_versions_tenant
    ON core_model_active_versions
    FOR ALL
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));

COMMIT;
