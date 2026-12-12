-- Durable tenant-isolated associative memory. Apply with migration role.
BEGIN;

CREATE TABLE IF NOT EXISTS core_neural_memories (
    tenant_id TEXT NOT NULL,
    entry_id TEXT NOT NULL,
    vector_width INTEGER NOT NULL CHECK (vector_width BETWEEN 1 AND 8192),
    key_vector BYTEA NOT NULL,
    value_vector BYTEA NOT NULL,
    source TEXT NOT NULL,
    license_id TEXT NOT NULL,
    rights_verified BOOLEAN NOT NULL CHECK (rights_verified = TRUE),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, entry_id),
    CHECK (octet_length(key_vector) = vector_width * 4),
    CHECK (octet_length(value_vector) = vector_width * 4)
);

CREATE INDEX IF NOT EXISTS core_neural_memories_tenant_created_idx
    ON core_neural_memories (tenant_id, created_at DESC);

CREATE TABLE IF NOT EXISTS core_neural_memory_reinforcements (
    tenant_id TEXT NOT NULL,
    entry_id TEXT NOT NULL,
    support_count BIGINT NOT NULL CHECK (support_count > 0),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, entry_id),
    FOREIGN KEY (tenant_id, entry_id)
        REFERENCES core_neural_memories (tenant_id, entry_id) ON DELETE RESTRICT
);

CREATE OR REPLACE FUNCTION core_reject_neural_memory_mutation()
RETURNS trigger
LANGUAGE plpgsql
AS $$
BEGIN
    RAISE EXCEPTION 'core_neural_memories is append-only';
END;
$$;

DROP TRIGGER IF EXISTS core_neural_memories_immutable ON core_neural_memories;
CREATE TRIGGER core_neural_memories_immutable
    BEFORE UPDATE OR DELETE ON core_neural_memories
    FOR EACH ROW EXECUTE FUNCTION core_reject_neural_memory_mutation();

ALTER TABLE core_neural_memories ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_neural_memories FORCE ROW LEVEL SECURITY;
ALTER TABLE core_neural_memory_reinforcements ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_neural_memory_reinforcements FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS core_neural_memories_tenant ON core_neural_memories;
CREATE POLICY core_neural_memories_tenant ON core_neural_memories
    FOR ALL
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));

DROP POLICY IF EXISTS core_neural_memory_reinforcements_tenant
    ON core_neural_memory_reinforcements;
CREATE POLICY core_neural_memory_reinforcements_tenant
    ON core_neural_memory_reinforcements
    FOR ALL
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));

COMMIT;
