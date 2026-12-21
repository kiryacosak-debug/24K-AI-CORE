-- Tenant/context/encoder-scoped dense retrieval index using pgvector.
BEGIN;
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS core_dense_memory_vectors (
    tenant_id TEXT NOT NULL,
    context_ref TEXT NOT NULL,
    memory_id TEXT NOT NULL,
    encoder_id TEXT NOT NULL,
    encoder_fingerprint CHAR(64) NOT NULL,
    embedding vector NOT NULL,
    content TEXT NOT NULL,
    content_sha256 CHAR(64) NOT NULL,
    memory_type TEXT NOT NULL,
    source TEXT NOT NULL,
    license_id TEXT NOT NULL,
    rights_provenance TEXT NOT NULL,
    rights_verified BOOLEAN NOT NULL CHECK (rights_verified = TRUE),
    confidence DOUBLE PRECISION NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
    tags TEXT[] NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (tenant_id, context_ref, encoder_fingerprint, memory_id)
);
CREATE INDEX IF NOT EXISTS core_dense_memory_vectors_scope
    ON core_dense_memory_vectors (tenant_id, context_ref, encoder_fingerprint);
CREATE INDEX IF NOT EXISTS core_dense_memory_vectors_embedding_hnsw
    ON core_dense_memory_vectors USING hnsw (embedding vector_cosine_ops);
ALTER TABLE core_dense_memory_vectors ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_dense_memory_vectors FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS core_dense_memory_vectors_tenant ON core_dense_memory_vectors;
CREATE POLICY core_dense_memory_vectors_tenant ON core_dense_memory_vectors
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));
CREATE OR REPLACE FUNCTION core_reject_dense_memory_mutation()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'core_dense_memory_vectors is append-only';
END;
$$;
DROP TRIGGER IF EXISTS core_dense_memory_vectors_immutable ON core_dense_memory_vectors;
CREATE TRIGGER core_dense_memory_vectors_immutable
    BEFORE UPDATE OR DELETE ON core_dense_memory_vectors
    FOR EACH ROW EXECUTE FUNCTION core_reject_dense_memory_mutation();
COMMIT;
