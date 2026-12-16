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
    ingestion_state TEXT NOT NULL DEFAULT 'ready_for_training'
        CHECK (ingestion_state IN ('pending_memory','memory_committed','ready_for_training')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, example_id),
    UNIQUE (tenant_id, text_sha256)
);

-- Also upgrades databases created by an earlier draft of this migration.
ALTER TABLE core_cognitive_experiences
    ADD COLUMN IF NOT EXISTS ingestion_state TEXT NOT NULL DEFAULT 'ready_for_training'
    CHECK (ingestion_state IN ('pending_memory','memory_committed','ready_for_training'));

CREATE INDEX IF NOT EXISTS core_cognitive_experiences_groups_idx
    ON core_cognitive_experiences (tenant_id, group_id, example_id);
CREATE INDEX IF NOT EXISTS core_cognitive_experiences_created_idx
    ON core_cognitive_experiences (tenant_id, created_at DESC);
CREATE INDEX IF NOT EXISTS core_cognitive_experiences_recovery_idx
    ON core_cognitive_experiences (tenant_id, ingestion_state, created_at);

CREATE OR REPLACE FUNCTION core_reject_cognitive_experience_mutation()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'UPDATE'
       AND NEW.tenant_id = OLD.tenant_id
       AND NEW.example_id = OLD.example_id
       AND NEW.group_id = OLD.group_id
       AND NEW.text = OLD.text
       AND NEW.text_sha256 = OLD.text_sha256
       AND NEW.action_id = OLD.action_id
       AND NEW.value_target = OLD.value_target
       AND NEW.source = OLD.source
       AND NEW.license_id = OLD.license_id
       AND NEW.rights_verified = OLD.rights_verified
       AND NEW.created_at = OLD.created_at
       AND ((OLD.ingestion_state = 'pending_memory' AND NEW.ingestion_state = 'memory_committed')
         OR (OLD.ingestion_state = 'memory_committed' AND NEW.ingestion_state = 'ready_for_training'))
    THEN
        RETURN NEW;
    END IF;
    RAISE EXCEPTION 'cognitive experience payload is immutable; only forward lifecycle transitions are allowed';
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
