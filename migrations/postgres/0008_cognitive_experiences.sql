-- Shared append-only verified experience corpus for multi-worker learning.
BEGIN;

CREATE TABLE IF NOT EXISTS core_cognitive_experiences (
    tenant_id TEXT NOT NULL,
    example_id TEXT NOT NULL,
    group_id TEXT NOT NULL CHECK (length(group_id) BETWEEN 1 AND 256),
    text TEXT NOT NULL CHECK (length(text) BETWEEN 1 AND 1000000),
    text_sha256 CHAR(64) NOT NULL CHECK (text_sha256 ~ '^[0-9a-f]{64}$'),
    action_id TEXT NOT NULL CHECK (length(action_id) BETWEEN 1 AND 256),
    value_target DOUBLE PRECISION NOT NULL CHECK (value_target >= 0 AND value_target <= 1),
    source TEXT NOT NULL CHECK (length(source) BETWEEN 1 AND 512),
    license_id TEXT NOT NULL CHECK (length(license_id) BETWEEN 1 AND 512),
    rights_verified BOOLEAN NOT NULL CHECK (rights_verified = TRUE),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, example_id),
    UNIQUE (tenant_id, text_sha256)
);

CREATE INDEX IF NOT EXISTS core_cognitive_experiences_groups_idx
    ON core_cognitive_experiences (tenant_id, group_id, example_id);
CREATE INDEX IF NOT EXISTS core_cognitive_experiences_created_idx
    ON core_cognitive_experiences (tenant_id, created_at DESC);

CREATE OR REPLACE FUNCTION core_reject_cognitive_experience_mutation()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'core_cognitive_experiences is append-only';
END;
$$;

DROP TRIGGER IF EXISTS core_cognitive_experiences_immutable ON core_cognitive_experiences;
CREATE TRIGGER core_cognitive_experiences_immutable
    BEFORE UPDATE OR DELETE ON core_cognitive_experiences
    FOR EACH ROW EXECUTE FUNCTION core_reject_cognitive_experience_mutation();

ALTER TABLE core_cognitive_experiences ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_cognitive_experiences FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS core_cognitive_experiences_tenant ON core_cognitive_experiences;
CREATE POLICY core_cognitive_experiences_tenant ON core_cognitive_experiences
    FOR ALL
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));

COMMIT;
