-- Append-only lineage for every completed native cognitive learning cycle.
BEGIN;

CREATE TABLE IF NOT EXISTS core_cognitive_learning_cycles (
    cycle_id TEXT NOT NULL CHECK (length(cycle_id) BETWEEN 1 AND 64),
    tenant_id TEXT NOT NULL,
    model_id TEXT NOT NULL CHECK (length(model_id) BETWEEN 1 AND 128),
    candidate_version TEXT NOT NULL CHECK (length(candidate_version) BETWEEN 1 AND 128),
    dataset_sha256 CHAR(64) NOT NULL CHECK (dataset_sha256 ~ '^[0-9a-f]{64}$'),
    examples INTEGER NOT NULL CHECK (examples > 0),
    status TEXT NOT NULL CHECK (status IN ('candidate_registered','candidate_rejected')),
    baseline_sha256 CHAR(64) NOT NULL CHECK (baseline_sha256 ~ '^[0-9a-f]{64}$'),
    candidate_sha256 CHAR(64) NOT NULL CHECK (candidate_sha256 ~ '^[0-9a-f]{64}$'),
    baseline_metrics JSONB NOT NULL CHECK (jsonb_typeof(baseline_metrics) = 'object'),
    candidate_metrics JSONB NOT NULL CHECK (jsonb_typeof(candidate_metrics) = 'object'),
    rejection_reasons TEXT[] NOT NULL DEFAULT '{}',
    registered_artifact_ref TEXT,
    created_by TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (tenant_id, cycle_id),
    CHECK (
        (status = 'candidate_registered' AND registered_artifact_ref IS NOT NULL
            AND cardinality(rejection_reasons) = 0)
        OR
        (status = 'candidate_rejected' AND registered_artifact_ref IS NULL
            AND cardinality(rejection_reasons) > 0)
    )
);

CREATE INDEX IF NOT EXISTS core_cognitive_learning_cycles_model_history_idx
    ON core_cognitive_learning_cycles (tenant_id, model_id, created_at DESC);

CREATE OR REPLACE FUNCTION core_reject_cognitive_learning_cycle_mutation()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'cognitive learning cycle history is append-only';
END;
$$;

DROP TRIGGER IF EXISTS core_cognitive_learning_cycles_immutable
    ON core_cognitive_learning_cycles;
CREATE TRIGGER core_cognitive_learning_cycles_immutable
    BEFORE UPDATE OR DELETE ON core_cognitive_learning_cycles
    FOR EACH ROW EXECUTE FUNCTION core_reject_cognitive_learning_cycle_mutation();

ALTER TABLE core_cognitive_learning_cycles ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_cognitive_learning_cycles FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS core_cognitive_learning_cycles_tenant
    ON core_cognitive_learning_cycles;
CREATE POLICY core_cognitive_learning_cycles_tenant
    ON core_cognitive_learning_cycles
    FOR ALL
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));

COMMIT;
