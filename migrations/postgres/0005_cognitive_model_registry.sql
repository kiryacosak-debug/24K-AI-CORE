-- Tenant-scoped immutable cognitive model versions and atomic active pointers.
BEGIN;

CREATE TABLE IF NOT EXISTS core_cognitive_model_versions (
    tenant_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    version TEXT NOT NULL,
    architecture_id TEXT NOT NULL,
    architecture_revision TEXT NOT NULL,
    checkpoint_sha256 CHAR(64) NOT NULL CHECK (checkpoint_sha256 ~ '^[0-9a-f]{64}$'),
    artifact_ref TEXT NOT NULL CHECK (length(artifact_ref) BETWEEN 1 AND 1024),
    baseline_metrics JSONB NOT NULL,
    candidate_metrics JSONB NOT NULL,
    baseline_sha256 CHAR(64) NOT NULL CHECK (baseline_sha256 ~ '^[0-9a-f]{64}$'),
    candidate_sha256 CHAR(64) NOT NULL CHECK (candidate_sha256 ~ '^[0-9a-f]{64}$'),
    created_by TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    approved BOOLEAN NOT NULL DEFAULT TRUE CHECK (approved = TRUE),
    PRIMARY KEY (tenant_id, model_id, version),
    CHECK (tenant_id = created_by)
);

CREATE TABLE IF NOT EXISTS core_cognitive_model_active (
    tenant_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    active_version TEXT NOT NULL,
    updated_by TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, model_id),
    FOREIGN KEY (tenant_id, model_id, active_version)
        REFERENCES core_cognitive_model_versions(tenant_id, model_id, version)
        ON DELETE RESTRICT,
    CHECK (tenant_id = updated_by)
);

CREATE TABLE IF NOT EXISTS core_cognitive_model_activation_events (
    event_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    previous_version TEXT,
    active_version TEXT NOT NULL,
    action TEXT NOT NULL CHECK (action IN ('activate', 'rollback')),
    reason TEXT NOT NULL CHECK (length(reason) BETWEEN 1 AND 256),
    actor_subject TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    FOREIGN KEY (tenant_id, model_id, active_version)
        REFERENCES core_cognitive_model_versions(tenant_id, model_id, version)
        ON DELETE RESTRICT,
    CHECK (tenant_id = actor_subject)
);

CREATE INDEX IF NOT EXISTS core_cognitive_model_versions_idx
    ON core_cognitive_model_versions (tenant_id, model_id, created_at DESC);
CREATE INDEX IF NOT EXISTS core_cognitive_model_activation_history_idx
    ON core_cognitive_model_activation_events (tenant_id, model_id, event_id);

CREATE OR REPLACE FUNCTION core_reject_model_registry_mutation()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'cognitive model version and activation history are immutable';
END;
$$;

DROP TRIGGER IF EXISTS core_cognitive_model_versions_immutable ON core_cognitive_model_versions;
CREATE TRIGGER core_cognitive_model_versions_immutable
    BEFORE UPDATE OR DELETE ON core_cognitive_model_versions
    FOR EACH ROW EXECUTE FUNCTION core_reject_model_registry_mutation();

DROP TRIGGER IF EXISTS core_cognitive_model_activation_events_immutable ON core_cognitive_model_activation_events;
CREATE TRIGGER core_cognitive_model_activation_events_immutable
    BEFORE UPDATE OR DELETE ON core_cognitive_model_activation_events
    FOR EACH ROW EXECUTE FUNCTION core_reject_model_registry_mutation();

ALTER TABLE core_cognitive_model_versions ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_cognitive_model_versions FORCE ROW LEVEL SECURITY;
ALTER TABLE core_cognitive_model_active ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_cognitive_model_active FORCE ROW LEVEL SECURITY;
ALTER TABLE core_cognitive_model_activation_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_cognitive_model_activation_events FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS core_cognitive_model_versions_tenant ON core_cognitive_model_versions;
CREATE POLICY core_cognitive_model_versions_tenant ON core_cognitive_model_versions
    FOR ALL USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));

DROP POLICY IF EXISTS core_cognitive_model_active_tenant ON core_cognitive_model_active;
CREATE POLICY core_cognitive_model_active_tenant ON core_cognitive_model_active
    FOR ALL USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));

DROP POLICY IF EXISTS core_cognitive_model_activation_events_select ON core_cognitive_model_activation_events;
CREATE POLICY core_cognitive_model_activation_events_select ON core_cognitive_model_activation_events
    FOR SELECT USING (tenant_id = current_setting('app.tenant_id', true));
DROP POLICY IF EXISTS core_cognitive_model_activation_events_insert ON core_cognitive_model_activation_events;
CREATE POLICY core_cognitive_model_activation_events_insert ON core_cognitive_model_activation_events
    FOR INSERT WITH CHECK (
        tenant_id = current_setting('app.tenant_id', true)
        AND actor_subject = current_setting('app.tenant_id', true)
    );

COMMIT;
