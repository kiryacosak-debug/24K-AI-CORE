-- Defense-in-depth tenant isolation and immutability for provenance memory.
BEGIN;
CREATE TABLE IF NOT EXISTS core_provenance_memory_records (
    tenant_id TEXT NOT NULL,
    memory_id TEXT NOT NULL,
    content TEXT NOT NULL,
    memory_type TEXT NOT NULL,
    source TEXT NOT NULL,
    license_id TEXT NOT NULL,
    rights_verified BOOLEAN NOT NULL CHECK (rights_verified = TRUE),
    provenance TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    tags JSONB NOT NULL DEFAULT '[]'::jsonb,
    confidence DOUBLE PRECISION NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
    PRIMARY KEY (tenant_id, memory_id)
);
CREATE INDEX IF NOT EXISTS core_provenance_records_tenant_created
    ON core_provenance_memory_records (tenant_id, created_at DESC);
ALTER TABLE core_provenance_memory_records ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_provenance_memory_records FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS core_provenance_memory_records_tenant
    ON core_provenance_memory_records;
CREATE POLICY core_provenance_memory_records_tenant
    ON core_provenance_memory_records
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));
CREATE OR REPLACE FUNCTION core_reject_provenance_memory_mutation()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'core_provenance_memory_records is append-only';
END;
$$;
DROP TRIGGER IF EXISTS core_provenance_memory_records_immutable
    ON core_provenance_memory_records;
CREATE TRIGGER core_provenance_memory_records_immutable
    BEFORE UPDATE OR DELETE ON core_provenance_memory_records
    FOR EACH ROW EXECUTE FUNCTION core_reject_provenance_memory_mutation();
COMMIT;
