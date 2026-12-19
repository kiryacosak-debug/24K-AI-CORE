-- Defense-in-depth tenant isolation and immutability for provenance memory.
BEGIN;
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
